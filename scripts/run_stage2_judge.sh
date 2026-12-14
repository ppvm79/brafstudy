#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="${PYTHON_BIN:-python3}"
rm -f results/logs/stage2_judge.DONE

echo "=== [1/2] STAGE 2A JUDGE: 8 Brand-New Single-Agent Finalists (5 HT-29 cells x 4,096 tok) ==="
N_CELLS=5 MAX_NEW_TOKENS=4096 $PY -u src/brafscreen.py drugs data/libraries/stage2_singles_rdkit.csv

echo "=== [2/2] STAGE 2B JUDGE: 10 Top Backup Combination Finalists (5 HT-29 cells x 4,096 tok) ==="
N_CELLS=5 MAX_NEW_TOKENS=4096 $PY -u src/brafscreen.py combos data/libraries/stage2_combos_rdkit.csv

touch results/logs/stage2_judge.DONE
echo "=== STAGE 2 FULL 4,096-TOK JUDGE COMPLETE ==="
