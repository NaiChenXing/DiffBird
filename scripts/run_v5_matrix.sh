#!/usr/bin/env bash
# v5 matrix: B protocol (ImageNet normalization + val_worst_group selection).
# Usage: bash scripts/run_v5_matrix.sh [gpu=3] [out_dir=outputs/s3_v5]
set -euo pipefail
cd "$(dirname "$0")/.."
GPU="${1:-3}"
OUT="${2:-outputs/s3_v5}"
mkdir -p "$OUT"

# 1) base synthetic set (300 per combo = 600): main runs and controls
bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/syn_base \
  --set gen.use_per_combo=300 \
  --set 'runs=[{name: erm},{name: diff},{name: dup},{name: randaug},{name: wronglabel}]'

# 2) style prompt set (300 per combo = 600): main method
bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/gen_style300 \
  --set gen.prompt_set=style --set gen.per_combo=300 --set gen.use_per_combo=null \
  --set 'runs=[{name: diff_style}]'

# 3) style prompt set, lighter (150 per combo = 300): ratio ablation
bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/gen_style300 \
  --set gen.prompt_set=style --set gen.per_combo=300 --set gen.use_per_combo=150 \
  --set 'runs=[{name: diff_style150}]'

# 4) robust baselines + DRO weighting fix
bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/syn_base --set gen.use_per_combo=300 \
  --set 'runs=[{name: groupdro},{name: diff_dro_fix}]'

bash scripts/report.sh --root "$OUT"
echo "V5_MATRIX_DONE"
