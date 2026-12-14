#!/usr/bin/env python3
"""
RTX-safe, accuracy-gated GPU queue runner for brafstudy.

Waits until the active rdkit46 brafscreen.py run finishes completely (zero GPU overlap),
checks whether the RDKit SMILES fix passes the 46-drug HT-29 accuracy gate, and if so
sequentially runs:
  Branch A: drugs_nextgen_backup_rdkit.csv (27 next-gen post-BRAF/EGFR backup drugs)
  Branch B: combos_nextgen_rdkit.csv       (14 high-rationale non-SOC 2-drug combos)

Outputs:
  - next_branches_status.txt
  - nextgen_backup_run.log & nextgen_backup_summary.txt
  - combos_nextgen_run.log & combos_nextgen_summary.txt
"""
import csv
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).parent
PYTHON = "/home/faverfi/cellgemma-env/bin/python"
STATUS_FILE = BASE_DIR / "next_branches_status.txt"
RDKIT_EVAL = BASE_DIR / "rdkit46_eval.txt"

GATE_MIN_SPEARMAN = 0.35
GATE_MIN_PEARSON = 0.50


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(STATUS_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def other_brafscreen_running():
    out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    my_pid = os.getpid()
    pids = []
    for ln in out.splitlines():
        if "brafscreen.py" in ln and str(my_pid) not in ln:
            parts = ln.strip().split(None, 1)
            if parts and parts[0].isdigit():
                pids.append(int(parts[0]))
    return pids


def parse_eval_metrics(path):
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    med_rho, med_r, pool_rho, pool_r, cg_med = None, None, None, None, None
    m = re.search(r"Median ERK vs plate mean\s*:\s*Spearman rho\s*=\s*([+-]?\d+\.\d+)\s*\|\s*Pearson r\s*=\s*([+-]?\d+\.\d+)", txt)
    if m:
        med_rho, med_r = float(m.group(1)), float(m.group(2))
    m2 = re.search(r"Pooled ERK vs plate mean\s*:\s*Spearman rho\s*=\s*([+-]?\d+\.\d+)\s*\|\s*Pearson r\s*=\s*([+-]?\d+\.\d+)", txt)
    if m2:
        pool_rho, pool_r = float(m2.group(1)), float(m2.group(2))
    m3 = re.search(r"median CG\s*=\s*([+-]?\d+\.\d+)", txt)
    if m3:
        cg_med = float(m3.group(1))
    return dict(med_rho=med_rho, med_r=med_r, pool_rho=pool_rho, pool_r=pool_r, cg_med=cg_med)


def summarize_latest_run(out_path, title):
    """Write a clean multi-panel summary (ERK pooled+median, DUSP6, SPRY4, Arrest, Apoptosis, Immune, Escape) for the latest run in results_v2.csv."""
    import brafscreen as b
    import evaluate_benchmark as eb

    rows = list(csv.DictReader(open(BASE_DIR / "results_v2.csv", encoding="utf-8")))
    latest_rid = rows[-1]["run_id"]
    run_rows = [r for r in rows if r["run_id"] == latest_rid]
    controls = b.load_local_controls(BASE_DIR / run_rows[0]["controls_file"])
    core_genes = sorted(b.load_genes(b.GENES_CSV))
    decoder, mean_deltas = b.load_decoder("tahoe")

    used_cells = sorted({int(r["cell_idx"]) for r in run_rows})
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
    ms_erk = float(np.mean(np.log2((base_counts_mean[core_idxs] + eb.EPS) / (ctrl_counts_mean[core_idxs] + eb.EPS))))

    by_name = defaultdict(list)
    for r in run_rows:
        by_name[(r["name"], r["concentration_uM"])].append(r)

    table = []
    for (name, conc), rs in by_name.items():
        pred_counts, cell_erks, dn_lens = [], [], []
        tr = 0
        for r in rs:
            ce, bl = ctrl_cache[int(r["cell_idx"])]
            up, dn, _ = b.parse_genes(r["response"], g2i)
            pe, _ = b.reconstruct(up, dn, g2i, ce, bl, decoder)
            pe_c, ce_c = np.expm1(pe), np.expm1(ce)
            pred_counts.append(pe_c)
            cell_erks.append(float(np.mean(np.log2((pe_c[core_idxs] + eb.EPS) / (ce_c[core_idxs] + eb.EPS)))))
            dn_lens.append(len(dn))
            tr += int(r["truncated"])
        pm = np.mean(pred_counts, axis=0)
        erk_pool = float(np.mean(np.log2((pm[core_idxs] + eb.EPS) / (ctrl_counts_mean[core_idxs] + eb.EPS))))
        erk_med = float(np.median(cell_erks))
        d6 = float(np.log2((pm[g2i["DUSP6"]] + eb.EPS) / (ctrl_counts_mean[g2i["DUSP6"]] + eb.EPS)))
        s4 = float(np.log2((pm[g2i["SPRY4"]] + eb.EPS) / (ctrl_counts_mean[g2i["SPRY4"]] + eb.EPS)))
        erbb3 = float(np.log2((pm[g2i["ERBB3"]] + eb.EPS) / (ctrl_counts_mean[g2i["ERBB3"]] + eb.EPS)))
        arr = float(np.mean([float(r["arrest_mean_lfc"]) for r in rs]))
        apo = float(np.mean([float(r["apoptosis_mean_lfc"]) for r in rs]))
        imm = float(np.mean([float(r["immune_mean_lfc"]) for r in rs]))
        table.append((erk_med, erk_pool, d6, s4, erbb3, arr, apo, imm, len(rs), tr, int(np.median(dn_lens)), name, conc))

    table.sort(key=lambda x: x[0])  # Most negative median ERK first
    lines = [
        f"{title}",
        f"Run: {latest_rid} | rows={len(run_rows)} | cells={used_cells} | max_new_tokens={run_rows[0]['max_new_tokens']}",
        f"Mean-Shift baseline 12-gene ERK log2FC = {ms_erk:+.3f} (more negative = stronger predicted ERK shutdown)",
        "",
        f"{'Condition':42} {'n':>2} {'Tr':>2} {'dn':>4} {'MedERK':>7} {'PoolERK':>7} {'DUSP6':>6} {'SPRY4':>6} {'ERBB3':>6} {'Arr_l1p':>7} {'Apo_l1p':>7} {'Imm_l1p':>7}",
        "-" * 116,
    ]
    for row in table:
        erk_med, erk_pool, d6, s4, erbb3, arr, apo, imm, n, tr, mdn, name, conc = row
        lines.append(
            f"{name[:42]:42} {n:2d} {tr:2d} {mdn:4d} {erk_med:+7.3f} {erk_pool:+7.3f} {d6:+6.2f} {s4:+6.2f} {erbb3:+6.2f} {arr:+7.4f} {apo:+7.4f} {imm:+7.4f}"
        )
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote summary ({len(table)} conditions) to {out_path}")


def run_branch(mode, csv_file, log_file, summary_file, title, n_cells=5, max_tok=4096):
    # Safety check: ensure no other brafscreen.py is running
    while other_brafscreen_running():
        log("Waiting 30s for GPU to be completely clear before starting next branch...")
        time.sleep(30)
    env = os.environ.copy()
    env["N_CELLS"] = str(n_cells)
    env["MAX_NEW_TOKENS"] = str(max_tok)
    cmd = [PYTHON, "-u", str(BASE_DIR / "brafscreen.py"), mode, str(BASE_DIR / csv_file)]
    log(f"Starting {title}: N_CELLS={n_cells} MAX_NEW_TOKENS={max_tok} {mode} {csv_file}")
    with open(BASE_DIR / log_file, "w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, cwd=str(BASE_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
    if rc != 0:
        log(f"ERROR: {title} exited with code {rc} (see {log_file})")
        return False
    log(f"Finished {title} cleanly (exit 0).")
    summarize_latest_run(BASE_DIR / summary_file, title)
    return True


def main():
    watch_pid = int(sys.argv[1]) if len(sys.argv) > 1 else None
    STATUS_FILE.write_text("", encoding="utf-8")
    log(f"Queue manager started. Watching rdkit46 PID={watch_pid} (strict 1-GPU-job-at-a-time).")

    while True:
        alive = pid_alive(watch_pid) if watch_pid else bool(other_brafscreen_running())
        if not alive:
            break
        time.sleep(30)

    log("rdkit46 brafscreen.py exited! Waiting 20s for rdkit46_eval.txt to finish writing...")
    time.sleep(20)

    # Ensure rdkit46_eval.txt exists (generate if not yet written)
    if not RDKIT_EVAL.exists() or RDKIT_EVAL.stat().st_size == 0:
        log("rdkit46_eval.txt not found yet; generating it now...")
        out = subprocess.check_output([PYTHON, str(BASE_DIR / "evaluate_benchmark.py")], cwd=str(BASE_DIR), text=True)
        RDKIT_EVAL.write_text(out, encoding="utf-8")

    metrics = parse_eval_metrics(RDKIT_EVAL)
    log(f"rdkit46 validation metrics: {metrics}")

    med_rho = metrics["med_rho"]
    med_r = metrics["med_r"]
    passed = (
        (med_rho is not None and med_rho >= GATE_MIN_SPEARMAN)
        or (med_r is not None and med_r >= GATE_MIN_PEARSON)
    )

    if not passed:
        log(
            f"GATE NOT MET (need med_rho>={GATE_MIN_SPEARMAN} or med_r>={GATE_MIN_PEARSON}; "
            f"got med_rho={med_rho}, med_r={med_r}). Stopping without launching uncalibrated GPU branches."
        )
        return

    log(f"GATE PASSED (med_rho={med_rho}, med_r={med_r})! Launching Branch A and Branch B sequentially on RTX 3090.")
    ok_a = run_branch(
        "drugs",
        "drugs_nextgen_backup_rdkit.csv",
        "nextgen_backup_run.log",
        "nextgen_backup_summary.txt",
        "Branch A: 27 Next-Gen Post-BRAF/EGFR Backup Drugs (RDKit SMILES, HT-29)",
        n_cells=5,
        max_tok=4096,
    )
    if ok_a:
        run_branch(
            "combos",
            "combos_nextgen_rdkit.csv",
            "combos_nextgen_run.log",
            "combos_nextgen_summary.txt",
            "Branch B: 14 High-Rationale Non-SOC Backup Combinations (RDKit SMILES, HT-29)",
            n_cells=5,
            max_tok=4096,
        )
    log("All queued GPU branches finished!")


if __name__ == "__main__":
    main()
