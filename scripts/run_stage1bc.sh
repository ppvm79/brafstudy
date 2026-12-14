#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="${PYTHON_BIN:-python3}"
rm -f results/logs/stage1bc.DONE

echo "=== [1/3] STAGE 1B: Top 202 drugs x 5 HT-29 pseudobulks ==="
$PY -u src/fast_screen.py data/libraries/stage1b_top250.csv --n-cells 5 \
  --out results/screens/stage1b_n5.csv --save-archive results/archives/stage1b_n5_htop.npz --log-every 25

echo "=== [2/3] STAGE 1B-BLIND: Top 202 drugs x 1 HT-29 pseudobulk (NAME-BLIND SMILES CHECK) ==="
$PY -u src/fast_screen.py data/libraries/stage1b_top250.csv --n-cells 1 --name-blind \
  --out results/screens/stage1b_nameblind.csv --log-every 50

echo "=== [3/3] STAGE 1C: 363 Backup 2-Drug Combinations x 3 HT-29 pseudobulks ==="
$PY -u src/fast_screen.py data/libraries/stage1c_combo_matrix_long.csv --combos --n-cells 3 \
  --out results/screens/stage1c_combos_n3.csv --save-archive results/archives/stage1c_combos_n3_htop.npz --log-every 50

touch results/logs/stage1bc.DONE
echo "=== STAGE 1B + 1C COMPLETE ==="
