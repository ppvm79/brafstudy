# BRAF V600E (MSS) Colorectal Cancer — High-Throughput CellGemma-E4B Drug Repurposing Pipeline

An open-science, GPU-accelerated computational screening and wet-lab triangulation framework built on Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) to identify and validate post-standard-of-care targeted therapies and 2-drug combinations for **microsatellite-stable (MSS) BRAF V600E colorectal cancer** across multiple genetic backgrounds (`HT-29`, plus `PIK3CA`-wild-type lines `COLO 205` and `SW1417`).

> **Research Disclaimer:** This repository is strictly for computational oncology research, benchmarking, and clinical-trial hypothesis generation. Virtual-cell scores and cell-line viability assays do **not** constitute medical advice or replace guidance from a GI medical oncologist.

---

## Key Technical Highlights

1. **RDKit Aromatic SMILES Standardization Fix:**
   Discovering that `google/cellgemma-e4b` was trained on **RDKit canonical aromatic isomeric SMILES** (`kekuleSmiles=False`) rather than PubChem Kekulé SMILES eliminated 6 major non-oncology false positives and lifted 46-drug Tahoe-100M HT-29 4,096-token rollout accuracy from Pearson $r = +0.384$ ($\rho = +0.151$) to **$r = +0.683$ ($\rho = +0.471$)**, with 114-gene median correlation $r = +0.607$ (beating the Mean-Shift baseline on 42/46 = 91% of drugs).
2. **Lossless BF16 1-Step Dual-Branch Scout Engine (`src/fast_screen.py` — 195× Faster & More Accurate):**
   Inspired by the dual-branch analytical log-probability method from [`cellgemma-open-repurposing`](https://github.com/TheMemeticist/cellgemma-open-repurposing), `src/fast_screen.py` runs exact BF16 KV-cache prefill + `activate_past_recording()` + `cache.crop(-1)` rollback (`r = 0.99996` vs. independent `B=1` passes) over all 19,720 genes on a single NVIDIA RTX 3090 (24 GB VRAM):
   - **Throughput:** ~5,980 drug-cells/hr (~1,994 drugs/hr at `n=3` pseudobulks; ~6,000 drugs/hr at `n=1`).
   - **Real Tahoe-100M HT-29 46-Drug Validation:** **Spearman $\rho = +0.730$, Pearson $r = +0.816$** (vs. $\rho = +0.471, r = +0.683$ for 4.5-hour 4,096-token rollouts) in **83 seconds**, with zero false positives in the top 10.
   - **Zero-GPU Rescoring Archives:** Saves FP16 `h_top` (`[N, 2, 2560]`) chunks for instant future re-scoring across any new gene signature without re-running the transformer.
3. **13,890-Drug Global Clinical Sweep + Name-Blind & 3-Line `PIK3CA`-WT Verification:**
   - Assembled **13,890 unique counterion-stripped clinical/FDA small molecules** (`ChEMBL Phase 1–4` + `Broad Drug Repurposing Hub` + curated oncology compounds; 0 multi-fragment salts) via `src/build_12k_library.py`.
   - Screened all 13,890 drugs on HT-29 (~2h 20m), re-verified the top 202 across 5 HT-29 pseudobulks + `--name-blind` SMILES anonymization, screened **363 non-SOC 2-drug backup combinations**, cross-checked finalists across `HT-29`, `COLO 205`, and `SW1417`, and verified top discoveries with full **4,096-token 5-cell Judge rollouts** (`src/brafscreen.py`) plus **170,951 real PharmacoDB cell-killing assays**.

---

## Repository Structure

```text
brafstudy/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── brafscreen.py          # Stage 2 Judge: full 4,096-token RDKit-standardized CellGemma-E4B engine
│   ├── fast_screen.py         # Stage 1 Scout: lossless BF16 1-step dual-branch scorer (~6,000 sims/hr)
│   ├── evaluate_benchmark.py  # Tahoe-100M HT-29 wet-lab ground-truth evaluator
│   └── build_12k_library.py   # ChEMBL + Broad Repurposing Hub counterion-aware RDKit library builder
├── scripts/
│   ├── build_stage1bc.py      # Builds Top-202 & 363-combination Stage 1B/1C screening panels
│   ├── run_stage1bc.sh        # Chained Stage 1B (n=5 + name-blind) & Stage 1C combo runner
│   ├── run_stage2_judge.sh    # Chained Stage 2 full 4,096-token Judge runner
│   └── build_trials_report.py # Generates de-identified Word (.docx) & EPUB3 (.epub) evaluation reports
├── data/
│   ├── gene_panels/           # Curated colorectal MAPK, arrest, apoptosis, immune & RTK-escape panels
│   ├── controls/              # Untreated baseline profiles (HT-29 pseudobulks, COLO 205, SW1417, etc.)
│   ├── libraries/             # RDKit canonicalized drug & combination screening panels (incl. 13,890-drug CSV)
│   └── reference/             # Local large datasets (gitignored: Tahoe-100M DE, PharmacoDB, API cache)
├── results/
│   ├── benchmarks/            # 46-drug validation outputs & 6-line PharmacoDB viability summary
│   ├── screens/               # Ranked CSVs from 13,890-drug sweep, Stage 1B/1C, NST-628 & Texas trial panels
│   ├── archives/              # Gitignored FP16 h_top .npz archives for zero-GPU rescoring
│   ├── raw/                   # Gitignored full 4,096-token raw rollout CSVs
│   └── logs/                  # Gitignored execution logs
├── docs/
│   ├── what_the_scores_mean.txt
│   └── archive/               # Early exploratory study notes
└── reports/                   # Gitignored local Word/EPUB clinical briefing reports
```

---

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Set `HF_TOKEN=...` in a local `.env` file (gitignored) if required to download `google/cellgemma-e4b`.

### 2. Match Your Target Tumor's DNA Profile & Select (or Add) the Baseline Cell Controls
CellGemma-E4B conditions on a cell's **baseline gene expression profile** (`19,720`-gene vocabulary, library-size normalized to `1543.0` and `log1p`-transformed) rather than raw DNA VCF files. Start by matching your target tumor's **DNA mutation profile** (from tissue NGS or ctDNA such as `Tempus xF+` / `Guardant360` — driver mutation, `MSS`/`MSI-H`, `KRAS`/`NRAS`, `PIK3CA`, `APC`/`TP53`/`SMAD4`) to the closest baseline file in `data/controls/`:

| Control File (`data/controls/`) | Cell Line | Core DNA Mutation Profile |
| :--- | :--- | :--- |
| `controls_ht29_pseudobulk.json` *(default)* | `HT-29` | `BRAF V600E`, `MSS`, `APC`, `TP53`, `SMAD4`, `KRAS`-WT, `PIK3CA P449T` (50-cell pseudobulks) |
| `controls_colo205.json` | `COLO 205` | `BRAF V600E`, `MSS`, `APC`, `TP53`, `SMAD4`, `KRAS`-WT, **`PIK3CA`-WT** |
| `controls_sw1417.json` | `SW1417` | `BRAF V600E`, `MSS`, `APC`, `TP53`, `SMAD4`, `KRAS`-WT, **`PIK3CA`-WT** |
| `controls_rko.json` | `RKO` | `BRAF V600E`, `MSI-H`, `PIK3CA H1047R` |
| `controls_c32.json` | `C32` | `BRAF V600E` melanoma reference |

**To add your own target tumor baseline** (another Tahoe-100M / DepMap cell line or patient-derived organoid scRNA-seq matching your tumor's DNA): save a JSON file in `data/controls/` with the same schema:
```json
{
  "cell_line": "YOUR_MODEL",
  "mutation": "BRAF p.V600E (MSS, KRAS-WT, PIK3CA-WT)",
  "genes": ["A1BG", "A1CF", "... (19,720 CellGemma genes)"],
  "cells": [
    {"cell_id": "pool_00", "expression": [0.0, 0.12, "... (19,720 log1p values, target_sum=1543.0)"]}
  ]
}
```
Then pass it to either engine via `--controls data/controls/your_tumor.json` (`src/fast_screen.py`) or `CONTROLS_FILE=data/controls/your_tumor.json` (`src/brafscreen.py`).

### 3. Run the 83-Second 46-Drug Benchmark (BF16 Scout)
```bash
python3 src/fast_screen.py data/libraries/drugs_benchmark_v2_rdkit46.csv \
  --benchmark --n-cells 3 --out results/benchmarks/fast46_bench_v2.csv
```

### 4. Screen Any Custom Drug or Combination Library (Across HT-29, COLO 205, or SW1417)
```bash
# Single agents (with resumable checkpointing & crash-safe h_top archive)
python3 src/fast_screen.py data/libraries/drugs_12k_clinical_rdkit.csv \
  --controls data/controls/controls_ht29_pseudobulk.json \
  --n-cells 1 --resume \
  --out results/screens/fast14k_ht29_n1.csv \
  --archive-dir results/archives/fast14k_ht29_htop_chunks

# 2-drug combinations on PIK3CA-WT COLO 205
python3 src/fast_screen.py data/libraries/texas_trials_combos.csv \
  --combos --controls data/controls/controls_colo205.json \
  --n-cells 5 --out results/screens/texas_combos_colo205.csv
```

### 5. Stage 2 Full 4,096-Token Judge Verification
```bash
N_CELLS=5 MAX_NEW_TOKENS=4096 python3 src/brafscreen.py drugs data/libraries/stage2_singles_rdkit.csv
N_CELLS=5 MAX_NEW_TOKENS=4096 python3 src/brafscreen.py combos data/libraries/stage2_combos_rdkit.csv
```

---

## Summary of Benchmark Performance (46 Tahoe-100M HT-29 Drugs @ 5.0 µM)

| Engine | Runtime (RTX 3090) | Speedup | Spearman $\rho$ (ERK) | Pearson $r$ (ERK) | Top-10 False Positives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Legacy Kekulé 8,192-tok rollout (10 cells) | ~18 hr | 1× | `+0.151` | `+0.384` | 6 |
| RDKit 4,096-tok Judge (`src/brafscreen.py`, 5 cells) | 4.5 hr | 4× | `+0.471` | `+0.683` | 0 |
| **RDKit 1-Step BF16 Scout (`src/fast_screen.py`, 3 cells)** | **83 sec** | **195×** | **`+0.730`** | **`+0.816`** | **0** |

## Acknowledgments
- [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Google DeepMind)
- [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M), [PharmacoDB](https://pharmacodb.ca/), [ChEMBL](https://www.ebi.ac.uk/chembl/), and the [Broad Drug Repurposing Hub](https://repo-hub.broadinstitute.org/)
- Dual-branch 1-step scoring and counterion-aware SMILES QC inspired by [`TheMemeticist/cellgemma-open-repurposing`](https://github.com/TheMemeticist/cellgemma-open-repurposing)
