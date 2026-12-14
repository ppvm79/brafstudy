#!/usr/bin/env python3
"""
Fast, exact 1-step lossless BF16 CellGemma-E4B scorer (Scout / Judge engine).

Inspired by the dual-branch analytical +/- log-probability method from
TheMemeticist/cellgemma-open-repurposing (CELLGEMMA_FAST_RECIPE.md), implemented
in pure lossless BF16 PyTorch for RTX 3090 (Ampere) using HF KV-cache prefill +
activate_past_recording() + cache.crop(-1) for exact dual-branch (+ and ' -')
readout over all 19,720 genes directly from h_top @ W_genes.T.

Validated on all 46 RDKit Tahoe-100M HT-29 drugs (n=3 cells, 83s, ~195x faster
than 4.5-hour 4,096-token rollouts):
  - Uncapped logit diff : Spearman rho = +0.730, Pearson r = +0.816 (n=1: rho=+0.700, r=+0.808)
  - Centered softcap    : Spearman rho = +0.713, Pearson r = +0.807, 114-gene med r = +0.34
  - 4.5-hr rollout ref  : Pooled rho = +0.471, r = +0.683 | Median rho = +0.406, r = +0.616

Supports:
  - Incremental checkpointing & --resume for multi-hour 12,000+ drug sweeps
  - Chunked h_top archive (--archive-dir) for crash-safe zero-GPU future rescoring
  - Mitochondrial MT-* DEG load QC (mt_frac across top-24 UP + top-24 DOWN)
  - --name-blind mode (anonymizes drug name -> "Compound" to verify structure-driven scoring)
  - Automatic metadata passthrough (clinical_phase, moa, target, pdb_6line_aac, pdb_ht29_aac)
"""
import argparse
import csv
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import brafscreen as b
import evaluate_benchmark as eb

BASE_DIR = Path(__file__).resolve().parent.parent

META_COLS = ["clinical_phase", "moa", "target", "disease_area", "oral", "pdb_6line_aac", "pdb_ht29_aac"]
SCORE_COLS = [
    "name", "conc", "erk_rank", "erk_cent",
    "dusp6", "spry4", "erbb3", "met", "bclxl", "mcl1", "myc",
    "arr", "apo", "imm", "esc", "mt_frac",
]


def load_gene_token_ids(tokenizer, genes):
    ids = []
    for g in genes:
        toks = tokenizer.encode(g, add_special_tokens=False)
        if len(toks) != 1:
            raise RuntimeError(f"Expected single-token gene for {g}, got {toks}")
        ids.append(toks[0])
    return torch.tensor(ids, dtype=torch.long)


def load_drugs_with_meta(path: Path, name_blind: bool = False):
    """Load drugs CSV preserving optional metadata columns and RDKit canonicalization."""
    items = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            name = (row.get("name") or row.get("drug") or "").strip()
            smi = (row.get("smiles") or "").strip()
            if not name or not smi:
                continue
            conc = float(row.get("concentration_uM") or 5.0)
            canon = b.canonicalize_smiles(smi)
            prompt_name = "Compound" if name_blind else name
            ptext = b.drug_text(prompt_name, canon, conc)
            meta = {k: (row.get(k) or "").strip() for k in META_COLS}
            items.append((name, conc, ptext, meta))
    return items


@torch.no_grad()
def score_prompt_dual_branch(model, tokenizer, prompt, plus_id, minus_id, W_genes, softcap):
    text = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)

    # Step 1: Prefill KV cache (logits_to_keep=1 avoids allocating 2.3GB prefill logits)
    pre = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    pkv = pre.past_key_values
    pkv.activate_past_recording()

    # Step 2: '+' branch
    plus_tok = torch.tensor([[plus_id]], device=model.device, dtype=torch.long)
    out_p = model(input_ids=plus_tok, cache=pkv, use_cache=True, output_hidden_states=True)
    h_p = out_p.hidden_states[-1][0, 0].float()

    # Step 3: Exact 1-token rollback across sliding + full + KV-shared layers -> '-' branch
    pkv.crop(-1)
    minus_tok = torch.tensor([[minus_id]], device=model.device, dtype=torch.long)
    out_m = model(input_ids=minus_tok, cache=pkv, use_cache=True, output_hidden_states=True)
    h_m = out_m.hidden_states[-1][0, 0].float()

    # Step 4: Project onto 19,720 gene tokens (13x smaller than full 262k lm_head)
    z_p = h_p @ W_genes.T
    z_m = h_m @ W_genes.T
    uncapped_diff = (z_p - z_m).cpu().numpy().astype(np.float32)

    if softcap:
        s_p = torch.tanh(z_p / softcap) * softcap
        s_m = torch.tanh(z_m / softcap) * softcap
    else:
        s_p, s_m = z_p, z_m
    centered_diff = ((s_p - s_p.mean()) - (s_m - s_m.mean())).cpu().numpy().astype(np.float32)

    h_top = torch.stack([h_p, h_m], dim=0).half().cpu().numpy()
    return uncapped_diff, centered_diff, h_top


def verify_exactness(model, tokenizer, prompt, plus_id, minus_id, W_genes, softcap):
    _, c_fast, _ = score_prompt_dual_branch(model, tokenizer, prompt, plus_id, minus_id, W_genes, softcap)
    text = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    with torch.no_grad():
        hp = model(
            input_ids=torch.cat([ids, torch.tensor([[plus_id]], device=model.device)], dim=1),
            logits_to_keep=1,
            output_hidden_states=True,
        ).hidden_states[-1][0, -1].float()
        hm = model(
            input_ids=torch.cat([ids, torch.tensor([[minus_id]], device=model.device)], dim=1),
            logits_to_keep=1,
            output_hidden_states=True,
        ).hidden_states[-1][0, -1].float()
        zp, zm = hp @ W_genes.T, hm @ W_genes.T
        if softcap:
            zp = torch.tanh(zp / softcap) * softcap
            zm = torch.tanh(zm / softcap) * softcap
        ref = ((zp - zp.mean()) - (zm - zm.mean())).cpu().numpy()
    max_err = float(np.abs(c_fast - ref).max())
    r = float(np.corrcoef(c_fast, ref)[0, 1])
    return max_err, r


def compute_mt_frac(vec, mt_mask):
    """Fraction of MT-* genes in balanced top-24 UP + top-24 DOWN (48 genes total)."""
    top_up = np.argpartition(vec, -24)[-24:]
    top_dn = np.argpartition(vec, 24)[:24]
    return float((mt_mask[top_up].sum() + mt_mask[top_dn].sum()) / 48.0)


def main():
    ap = argparse.ArgumentParser(description="Fast exact 1-step BF16 CellGemma-E4B scorer.")
    ap.add_argument("csv_path", help="Drugs CSV or Combos CSV with --combos")
    ap.add_argument("--combos", action="store_true", help="Input CSV is a combinations CSV")
    ap.add_argument("--controls", default=str(b.CONTROLS), help="Controls JSON file")
    ap.add_argument("--n-cells", type=int, default=3, help="Control pseudobulks per drug (1=6000/hr, 3=2000/hr)")
    ap.add_argument("--no-minus-space", action="store_true", help="Use bare '-' (236772) instead of default ' -' (753)")
    ap.add_argument("--name-blind", action="store_true", help="Replace drug name with 'Compound' in prompt")
    ap.add_argument("--benchmark", action="store_true", help="Evaluate directly against tahoe_ht29_groundtruth.csv")
    ap.add_argument("--out", default="", help="Output CSV path (written incrementally if --resume or large run)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out CSV by skipping completed names")
    ap.add_argument("--archive-dir", default="", help="Directory for crash-safe chunked h_top .npz files (500 items/chunk)")
    ap.add_argument("--save-archive", default="", help="Single .npz archive path (for smaller runs <= 1000 items)")
    ap.add_argument("--log-every", type=int, default=100, help="Progress log interval in items (default 100)")
    args = ap.parse_args()

    controls = b.load_local_controls(Path(args.controls))
    _, mean_deltas = b.load_decoder("tahoe")
    core_erk = sorted(b.load_genes(b.GENES_CSV))
    imm_w = b.load_signed_genes(b.IMMUNE_CSV)
    arr_w = b.load_signed_genes(b.ARREST_CSV)
    apo_w = b.load_signed_genes(b.APOPTOSIS_CSV)
    esc_w = b.load_signed_genes(b.ESCAPE_CSV)

    if args.combos:
        combos = b.load_combos(b.resolve_path(args.csv_path))
        items = []
        for label, parts in combos:
            concs = {c for _, _, c in parts}
            conc = next(iter(concs)) if len(concs) == 1 else "+".join(str(c) for _, _, c in parts)
            items.append((label, conc, b.combo_text(parts), {k: "" for k in META_COLS}))
    else:
        items = load_drugs_with_meta(b.resolve_path(args.csv_path), name_blind=args.name_blind)

    # Check resume state
    done_names = set()
    out_path = Path(args.out) if args.out else None
    fields = SCORE_COLS + META_COLS
    if args.resume and out_path and out_path.exists():
        with out_path.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                nm = (row.get("name") or "").strip()
                if nm:
                    done_names.add(nm)
        print(f"Resuming {out_path}: {len(done_names):,} items already completed, {len(items) - len(done_names):,} remaining.")

    arch_dir = Path(args.archive_dir) if args.archive_dir else None
    chunk_idx = 0
    if arch_dir:
        arch_dir.mkdir(parents=True, exist_ok=True)
        existing_chunks = sorted(arch_dir.glob("chunk_*.npz"))
        if existing_chunks:
            chunk_idx = int(existing_chunks[-1].stem.split("_")[1]) + 1

    pending_items = [it for it in items if it[0] not in done_names]
    if not pending_items:
        print("All items already scored! Nothing left to run.")
        return

    print("Loading CellGemma-E4B (100% lossless BF16)...")
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(b.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(b.MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()

    genes = [g.upper() for g in controls["genes"]]
    g2i = {g: i for i, g in enumerate(genes)}
    mt_mask = np.array([g.startswith("MT-") for g in genes], dtype=bool)
    gene_tok_ids_gpu = load_gene_token_ids(tokenizer, genes).to(model.device)
    W_genes = model.lm_head.weight.detach().index_select(0, gene_tok_ids_gpu).float()

    softcap = getattr(model.config, "final_logit_softcapping", None)
    if softcap is None and hasattr(model.config, "text_config"):
        softcap = getattr(model.config.text_config, "final_logit_softcapping", None)

    plus_id = tokenizer.encode("+", add_special_tokens=False)[0]
    minus_id = tokenizer.encode("-" if args.no_minus_space else " -", add_special_tokens=False)[0]
    n_cells = min(args.n_cells, len(controls["cells"]))
    print(
        f"Loaded in {time.time() - t_load:.1f}s | plus={plus_id} minus={minus_id} softcap={softcap} "
        f"| {len(pending_items):,} pending items x {n_cells} cells (name_blind={args.name_blind})"
    )

    cell_data = []
    for cidx in range(n_cells):
        gnames, ce, bl = b.load_control_cell(controls, cidx, mean_deltas)
        if cidx == 0:
            chk_prompt = b.build_prompt(pending_items[0][2], gnames, ce, bl)
            max_err, r_chk = verify_exactness(model, tokenizer, chk_prompt, plus_id, minus_id, W_genes, softcap)
            print(f"Exactness self-check vs independent B=1 forward passes: max_abs_diff={max_err:.4f}, r={r_chk:.8f}")
        cell_data.append((cidx, gnames, ce, bl))

    core_idxs = np.array([g2i[g] for g in core_erk])
    if arch_dir and not (arch_dir / "genes.npy").exists():
        np.save(arch_dir / "genes.npy", np.array(genes, dtype=object))

    def signed_score(vec, weights):
        vals = [float(vec[g2i[g]]) * w for g, w in weights.items() if g in g2i]
        return float(np.mean(vals)) if vals else 0.0

    # Open incremental CSV writer if streaming (--out specified and not benchmark-only overwrite)
    csv_f = None
    csv_w = None
    if out_path:
        write_hdr = not (args.resume and out_path.exists() and out_path.stat().st_size > 0)
        csv_f = out_path.open("a" if (args.resume and not write_hdr) else "w", newline="", encoding="utf-8")
        csv_w = csv.DictWriter(csv_f, fieldnames=fields)
        if write_hdr:
            csv_w.writeheader()
            csv_f.flush()

    t0 = time.time()
    n_scored = 0
    results = []
    want_arch = bool(args.save_archive or arch_dir)
    chunk_htops, chunk_meta = [], []
    all_htops, all_meta = [], []
    best_running = []  # (erk_rank, name, phase, moa)

    for idx_item, (name, conc, ptext, meta) in enumerate(pending_items, 1):
        cell_uncap, cell_cent = [], []
        for cidx, gnames, ce, bl in cell_data:
            prompt = b.build_prompt(ptext, gnames, ce, bl)
            u_diff, c_diff, htop = score_prompt_dual_branch(
                model, tokenizer, prompt, plus_id, minus_id, W_genes, softcap
            )
            cell_uncap.append(u_diff)
            cell_cent.append(c_diff)
            if want_arch:
                if arch_dir:
                    chunk_htops.append(htop)
                    chunk_meta.append((name, str(conc), cidx))
                if args.save_archive:
                    all_htops.append(htop)
                    all_meta.append((name, str(conc), cidx))
            n_scored += 1

        mean_u = np.mean(cell_uncap, axis=0)
        mean_c = np.mean(cell_cent, axis=0)
        row_dict = {
            "name": name,
            "conc": conc,
            "erk_rank": float(np.mean(mean_u[core_idxs])),
            "erk_cent": float(np.mean(mean_c[core_idxs])),
            "dusp6": float(mean_c[g2i["DUSP6"]]),
            "spry4": float(mean_c[g2i["SPRY4"]]),
            "erbb3": float(mean_c[g2i["ERBB3"]]),
            "met": float(mean_c[g2i["MET"]]) if "MET" in g2i else 0.0,
            "bclxl": float(mean_c[g2i["BCL2L1"]]),
            "mcl1": float(mean_c[g2i["MCL1"]]),
            "myc": float(mean_c[g2i["MYC"]]) if "MYC" in g2i else 0.0,
            "arr": signed_score(mean_c, arr_w),
            "apo": signed_score(mean_c, apo_w),
            "imm": signed_score(mean_c, imm_w),
            "esc": signed_score(mean_c, esc_w),
            "mt_frac": compute_mt_frac(mean_c, mt_mask),
            **meta,
        }
        if args.benchmark or len(pending_items) <= 600:
            row_dict["vec_c"] = mean_c
        results.append(row_dict)

        if csv_w:
            csv_w.writerow({k: f"{row_dict[k]:.4f}" if isinstance(row_dict[k], float) else row_dict[k] for k in fields})
            if idx_item % 50 == 0:
                csv_f.flush()

        # Flush chunked h_top archive every 500 items
        if arch_dir and idx_item % 500 == 0 and chunk_htops:
            np.savez_compressed(
                arch_dir / f"chunk_{chunk_idx:04d}.npz",
                h_top=np.stack(chunk_htops, axis=0),
                meta=np.array(chunk_meta, dtype=object),
            )
            chunk_idx += 1
            chunk_htops, chunk_meta = [], []

        best_running.append((row_dict["erk_rank"], name, meta.get("clinical_phase", ""), meta.get("moa", "")))
        if idx_item % args.log_every == 0 or idx_item == len(pending_items):
            el = time.time() - t0
            rate_hr = idx_item / (el / 3600.0)
            rem_min = (len(pending_items) - idx_item) / max(idx_item / el, 1e-6) / 60.0
            best_running.sort(key=lambda x: x[0])
            best_running = best_running[:10]
            top_str = ", ".join(f"{n}({v:+.1f})" for v, n, _, _ in best_running[:4])
            print(
                f"[{idx_item:5d}/{len(pending_items)}] {el/60:5.1f}m elapsed | {rate_hr:6,.0f} drugs/hr | "
                f"ETA {rem_min:5.1f}m | Top: {top_str}"
            )

    if csv_f:
        csv_f.flush()
        csv_f.close()

    if arch_dir and chunk_htops:
        np.savez_compressed(
            arch_dir / f"chunk_{chunk_idx:04d}.npz",
            h_top=np.stack(chunk_htops, axis=0),
            meta=np.array(chunk_meta, dtype=object),
        )
        print(f"Saved chunked h_top archive in {arch_dir}/ ({chunk_idx + 1} chunks)")

    if args.save_archive and all_htops:
        np.savez_compressed(
            args.save_archive,
            h_top=np.stack(all_htops, axis=0),
            meta=np.array(all_meta, dtype=object),
            genes=np.array(genes, dtype=object),
        )
        print(f"Saved h_top archive to {args.save_archive}")

    elapsed = time.time() - t0
    rate_cells = n_scored / (elapsed / 3600.0)
    rate_drugs = len(pending_items) / (elapsed / 3600.0)
    print(
        f"\nCompleted {n_scored:,} drug-cell evaluations ({len(pending_items):,} items x {n_cells} cells) in {elapsed:.1f}s "
        f"({elapsed/n_scored:.3f} s/cell | {rate_cells:,.0f} sims/hr | {rate_drugs:,.0f} drugs/hr)!\n"
    )

    if args.benchmark:
        gt = eb.load_ground_truth(core_erk)
        hdr = f"{'Drug':30} {'uM':>4} {'RankERK':>8} {'CentERK':>8} {'DUSP6':>7} {'SPRY4':>7} {'MT%':>5} {'Lab_ERK(max/avg)':>18} {'r_114g':>7}"
        print(hdr)
        print("-" * len(hdr))
        px_u, px_c, py_max, py_avg, r114s = [], [], [], [], []
        for r in sorted(results, key=lambda x: x["erk_rank"]):
            ds = f"{float(r['conc']):.1f}"
            plates = gt.get((r["name"], ds), [])
            if plates:
                best_erk = plates[0][2]
                avg_erk = sum(p[2] for p in plates) / len(plates)
                gmap = plates[0][3]
                common = [g for g in gmap if g in g2i]
                r114 = float(np.corrcoef([r["vec_c"][g2i[g]] for g in common], [gmap[g] for g in common])[0, 1])
                px_u.append(r["erk_rank"])
                px_c.append(r["erk_cent"])
                py_max.append(best_erk)
                py_avg.append(avg_erk)
                r114s.append(r114)
                lab_s = f"{best_erk:+.2f} / {avg_erk:+.2f}"
                r_s = f"{r114:+.2f}"
            else:
                lab_s, r_s = "n/a", "n/a"
            print(f"{r['name'][:30]:30} {ds:>4} {r['erk_rank']:+8.2f} {r['erk_cent']:+8.2f} {r['dusp6']:+7.2f} {r['spry4']:+7.2f} {r['mt_frac']*100:4.0f}% {lab_s:>18} {r_s:>7}")

        print(f"\n=== 1-STEP FAST SCORER vs REAL TAHOE-100M HT-29 GROUND TRUTH (n={len(px_u)} drugs) ===")
        print(f"  Uncapped ERK vs largest-n plate : Spearman rho = {eb.spearman(px_u, py_max):+.3f} | Pearson r = {float(np.corrcoef(px_u, py_max)[0, 1]):+.3f}")
        print(f"  Uncapped ERK vs plate mean      : Spearman rho = {eb.spearman(px_u, py_avg):+.3f} | Pearson r = {float(np.corrcoef(px_u, py_avg)[0, 1]):+.3f}")
        print(f"  Centered ERK vs plate mean      : Spearman rho = {eb.spearman(px_c, py_avg):+.3f} | Pearson r = {float(np.corrcoef(px_c, py_avg)[0, 1]):+.3f}")
        print(f"  114-gene direct log2FC corr     : mean r = {np.mean(r114s):+.3f} | median r = {np.median(r114s):+.3f}")
    else:
        hdr = f"{'Condition':32} {'RankERK':>8} {'CentERK':>8} {'ERBB3':>6} {'BCLXL':>6} {'MYC':>6} {'Apo':>6} {'MT%':>4}  {'MOA / Phase'}"
        print(hdr)
        print("-" * len(hdr))
        for r in sorted(results, key=lambda x: x["erk_rank"])[:40]:
            info = (r.get("moa") or r.get("clinical_phase") or "")[:36]
            print(
                f"{r['name'][:32]:32} {r['erk_rank']:+8.2f} {r['erk_cent']:+8.2f} "
                f"{r['erbb3']:+6.2f} {r['bclxl']:+6.2f} {r['myc']:+6.2f} "
                f"{r['apo']:+6.2f} {r['mt_frac']*100:3.0f}%  {info}"
            )


if __name__ == "__main__":
    main()
