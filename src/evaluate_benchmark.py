import csv
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

import brafscreen as b

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_CSV = BASE_DIR / "results" / "raw" / "results_v2.csv"
GT_CSV = BASE_DIR / "data" / "reference" / "tahoe_ht29_groundtruth.csv"
MIN_TRT_CELLS = 500
EPS = 1e-6


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")

    def rank(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j)
            for k in range(i, j + 1):
                out[order[k]] = avg_rank
            i = j + 1
        return out

    rx, ry = np.array(rank(xs)), np.array(rank(ys))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def load_ground_truth(core_genes):
    """Load Tahoe HT-29 pseudobulk DE grouped by (drug, conc_str, plate) for plates with n_cells_trt >= MIN_TRT_CELLS."""
    by_plate = defaultdict(dict)
    n_trt_map = {}
    with open(GT_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["log2FoldChange"] or not r["n_cells_trt"]:
                continue
            n_trt = int(float(r["n_cells_trt"]))
            if n_trt < MIN_TRT_CELLS:
                continue
            conc = float(r["concentration"])
            key = (r["drug"], f"{conc:.1f}", r["plate"])
            by_plate[key][r["gene_name"].upper()] = float(r["log2FoldChange"])
            n_trt_map[key] = n_trt

    grouped = defaultdict(list)
    for (drug, conc_s, plate), gmap in by_plate.items():
        core_vals = [gmap[g] for g in core_genes if g in gmap]
        if len(core_vals) == len(core_genes):
            erk_mean = sum(core_vals) / len(core_vals)
            grouped[(drug, conc_s)].append((n_trt_map[(drug, conc_s, plate)], plate, erk_mean, gmap))
    for k in grouped:
        grouped[k].sort(reverse=True)
    return grouped


def main():
    if not RESULTS_CSV.exists():
        raise SystemExit(f"Missing {RESULTS_CSV}")

    all_rows = list(csv.DictReader(open(RESULTS_CSV, encoding="utf-8")))
    if not all_rows:
        raise SystemExit(f"No rows in {RESULTS_CSV}")

    run_ids = []
    for r in all_rows:
        if r["run_id"] not in run_ids:
            run_ids.append(r["run_id"])

    # Parse optional CLI arguments:
    #   evaluate_benchmark.py                     -> latest run_id
    #   evaluate_benchmark.py --all-8192          -> combine all max_new_tokens=8192 runs (latest per drug+dose)
    #   evaluate_benchmark.py --dose 5.0          -> filter to a specific concentration (e.g. 5.0)
    #   evaluate_benchmark.py <run_id1> [run_id2] -> combine specific run_id(s)
    args = sys.argv[1:]
    combine_8192 = False
    dose_filter = None
    explicit_runs = []
    i = 0
    while i < len(args):
        if args[i] == "--all-8192":
            combine_8192 = True
            i += 1
        elif args[i] == "--dose" and i + 1 < len(args):
            dose_filter = f"{float(args[i + 1]):.1f}"
            i += 2
        else:
            explicit_runs.append(args[i])
            i += 1

    if combine_8192:
        selected_runs = [
            rid for rid in run_ids
            if any(r["run_id"] == rid and int(r["max_new_tokens"]) >= 8192 for r in all_rows)
        ]
        if not selected_runs:
            raise SystemExit(f"No 8192-token runs found. Available: {run_ids}")
    elif explicit_runs:
        missing = [rid for rid in explicit_runs if rid not in run_ids]
        if missing:
            raise SystemExit(f"Run(s) {missing!r} not found. Available: {run_ids}")
        selected_runs = explicit_runs
    else:
        selected_runs = [run_ids[-1]]

    # Deduplicate by (name, dose) keeping the latest selected run for each condition
    latest_run_for_cond = {}
    for rid in selected_runs:
        for r in all_rows:
            if r["run_id"] != rid:
                continue
            ds = f"{float(r['concentration_uM']):.1f}"
            if dose_filter and ds != dose_filter:
                continue
            latest_run_for_cond[(r["name"], ds)] = rid

    rows = [
        r for r in all_rows
        if r["run_id"] in selected_runs
        and (not dose_filter or f"{float(r['concentration_uM']):.1f}" == dose_filter)
        and latest_run_for_cond.get((r["name"], f"{float(r['concentration_uM']):.1f}")) == r["run_id"]
    ]
    if not rows:
        raise SystemExit(f"No matching rows for runs={selected_runs}, dose={dose_filter}")

    controls_set = sorted({r["controls_file"] for r in rows})
    if len(controls_set) != 1:
        raise SystemExit(f"Selected runs use mismatched controls files: {controls_set}")
    controls_name = controls_set[0]
    controls = b.load_local_controls(BASE_DIR / controls_name)
    core_genes = sorted(b.load_genes(b.GENES_CSV))
    decoder, mean_deltas = b.load_decoder("tahoe")

    n_trunc = sum(int(r["truncated"]) for r in rows)
    max_tok = sorted({r["max_new_tokens"] for r in rows})
    run_label = ", ".join(selected_runs)
    dose_label = f" | dose={dose_filter} uM" if dose_filter else ""
    print(f"Runs: {run_label}{dose_label} | rows={len(rows)} | controls={controls_name} | max_new_tokens={','.join(max_tok)} | truncated={n_trunc}/{len(rows)}")

    # Precompute control and analytical mean-shift baseline across all pools used in this run
    used_cells = sorted({int(r["cell_idx"]) for r in rows})
    ctrl_cache = {}
    genes_ref = None
    for cidx in used_cells:
        genes, ctrl_expr, baseline = b.load_control_cell(controls, cidx, mean_deltas)
        genes_ref = genes
        ctrl_cache[cidx] = (ctrl_expr, baseline)
    g2i = {g: i for i, g in enumerate(genes_ref)}
    core_idxs = [g2i[g] for g in core_genes]

    ctrl_counts_mean = np.mean([np.expm1(ctrl_cache[c][0]) for c in used_cells], axis=0)
    base_counts_mean = np.mean([np.expm1(ctrl_cache[c][1]) for c in used_cells], axis=0)
    ctrl_log1p_mean = np.mean([ctrl_cache[c][0] for c in used_cells], axis=0)
    base_delta_log1p = np.mean([ctrl_cache[c][1] - ctrl_cache[c][0] for c in used_cells], axis=0)

    mean_shift_erk_l2 = float(np.mean(np.log2((base_counts_mean[core_idxs] + EPS) / (ctrl_counts_mean[core_idxs] + EPS))))
    print(f"Analytical Mean-Shift baseline (0 residual genes) 12-gene ERK log2FC = {mean_shift_erk_l2:+.3f}\n")

    by_cond = defaultdict(list)
    for r in rows:
        by_cond[(r["name"], f"{float(r['concentration_uM']):.1f}")].append(r)

    gt = load_ground_truth(core_genes)

    header = (
        f"{'Drug':30} {'uM':>4} {'n':>2} {'Tr':>2} {'med_dn':>6} "
        f"{'Pred_ERK_l2':>11} {'Med_ERK_l2':>10} {'DUSP6_l2':>8} {'SPRY4_l2':>8} "
        f"{'Lab_ERK_l2 (plates)':>24} {'r_l1p(CG/MS)':>14}"
    )
    print(header)
    print("-" * len(header))

    rank_pairs_max_n = []
    rank_pairs_mean_pl = []
    med_pairs_max_n = []
    med_pairs_mean_pl = []
    corr_cg, corr_ms = [], []

    for (name, dose), rs in by_cond.items():
        pred_counts = []
        pred_deltas_l1p = []
        cell_erks = []
        dn_lens = []
        tr_cnt = 0
        for r in rs:
            cidx = int(r["cell_idx"])
            ctrl_expr, baseline = ctrl_cache[cidx]
            up, dn, _ = b.parse_genes(r["response"], g2i)
            pred_expr, pred_lfc = b.reconstruct(up, dn, g2i, ctrl_expr, baseline, decoder)
            pe_cnt = np.expm1(pred_expr)
            ce_cnt = np.expm1(ctrl_expr)
            cell_erks.append(float(np.mean(np.log2((pe_cnt[core_idxs] + EPS) / (ce_cnt[core_idxs] + EPS)))))
            pred_counts.append(pe_cnt)
            pred_deltas_l1p.append(pred_lfc)
            dn_lens.append(len(dn))
            tr_cnt += int(r["truncated"])

        p_mean = np.mean(pred_counts, axis=0)
        p_dl1p = np.mean(pred_deltas_l1p, axis=0)

        erk_l2 = float(np.mean(np.log2((p_mean[core_idxs] + EPS) / (ctrl_counts_mean[core_idxs] + EPS))))
        med_erk_l2 = float(np.median(cell_erks))
        d6_l2 = float(np.log2((p_mean[g2i["DUSP6"]] + EPS) / (ctrl_counts_mean[g2i["DUSP6"]] + EPS)))
        s4_l2 = float(np.log2((p_mean[g2i["SPRY4"]] + EPS) / (ctrl_counts_mean[g2i["SPRY4"]] + EPS)))

        plates = gt.get((name, dose), [])
        if plates:
            pl_str = " / ".join(f"{m:+.2f}(p{p})" for _, p, m, _ in plates)
            # Primary lab plate = largest treated cell count; also track plate average
            _, _, best_erk, best_gmap = plates[0]
            mean_pl_erk = sum(m for _, _, m, _ in plates) / len(plates)
            rank_pairs_max_n.append((erk_l2, best_erk, f"{name} {dose}"))
            rank_pairs_mean_pl.append((erk_l2, mean_pl_erk, f"{name} {dose}"))
            med_pairs_max_n.append((med_erk_l2, best_erk, f"{name} {dose}"))
            med_pairs_mean_pl.append((med_erk_l2, mean_pl_erk, f"{name} {dose}"))

            common = [g for g in best_gmap if g in g2i]
            real_l2_vec = np.array([best_gmap[g] for g in common])
            c_vec = np.array([ctrl_log1p_mean[g2i[g]] for g in common])
            exp_dl1p = np.log1p(np.expm1(c_vec) * np.clip(2.0 ** real_l2_vec, 0.0, 100.0)) - c_vec
            r_cg = float(np.corrcoef([p_dl1p[g2i[g]] for g in common], exp_dl1p)[0, 1])
            r_ms = float(np.corrcoef([base_delta_log1p[g2i[g]] for g in common], exp_dl1p)[0, 1])
            corr_cg.append(r_cg)
            corr_ms.append(r_ms)
            r_str = f"{r_cg:+.2f}/{r_ms:+.2f}"
        else:
            pl_str = "n<500 or control"
            r_str = "n/a"

        print(
            f"{name:30} {dose:>4} {len(rs):2d} {tr_cnt:2d} {int(np.median(dn_lens)):6d} "
            f"{erk_l2:+11.3f} {med_erk_l2:+10.3f} {d6_l2:+8.2f} {s4_l2:+8.2f} "
            f"{pl_str:>24} {r_str:>14}"
        )

    if rank_pairs_max_n:
        px = [x[0] for x in rank_pairs_max_n]
        mx = [x[0] for x in med_pairs_max_n]
        py_max = [x[1] for x in rank_pairs_max_n]
        py_avg = [x[1] for x in rank_pairs_mean_pl]
        n_beats_ms = sum(1 for a, c in zip(corr_cg, corr_ms) if a > c)
        print(f"\n=== Drug-dose ERK log2FC agreement (n={len(px)} conditions with lab n_trt>={MIN_TRT_CELLS}) ===")
        print(f"  Pooled ERK vs largest-n plate  : Spearman rho = {spearman(px, py_max):+.3f} | Pearson r = {float(np.corrcoef(px, py_max)[0, 1]):+.3f}")
        print(f"  Pooled ERK vs plate mean       : Spearman rho = {spearman(px, py_avg):+.3f} | Pearson r = {float(np.corrcoef(px, py_avg)[0, 1]):+.3f}")
        print(f"  Median ERK vs largest-n plate  : Spearman rho = {spearman(mx, py_max):+.3f} | Pearson r = {float(np.corrcoef(mx, py_max)[0, 1]):+.3f}")
        print(f"  Median ERK vs plate mean       : Spearman rho = {spearman(mx, py_avg):+.3f} | Pearson r = {float(np.corrcoef(mx, py_avg)[0, 1]):+.3f}")
        print(f"  114-gene log1p Pearson r: mean CG = {np.mean(corr_cg):+.3f} vs MS = {np.mean(corr_ms):+.3f} (gain = {np.mean(corr_cg) - np.mean(corr_ms):+.3f})")
        print(f"                            median CG = {np.median(corr_cg):+.3f} vs MS = {np.median(corr_ms):+.3f} | CG beats MS on {n_beats_ms}/{len(corr_cg)} ({100*n_beats_ms/len(corr_cg):.0f}%) conditions")


if __name__ == "__main__":
    main()
