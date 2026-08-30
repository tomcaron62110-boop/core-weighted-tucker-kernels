#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python "$ROOT/code/run_hsi_pavia_v11.py" --data-dir "$ROOT/data" --out-dir "$ROOT/results/pavia_v11"
for m in "Vector RBF" "Spectral RBF" "Tucker linear" "WSEK" "CW Gaussian" "CW Mexican Hat" "DuSK"; do
  python "$ROOT/code/run_pavia_method_v11.py" --root "$ROOT" --method "$m"
done
python "$ROOT/code/run_pavia_ksttm_v11.py"
python "$ROOT/code/combine_pavia_v11.py"
