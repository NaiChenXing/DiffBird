#!/usr/bin/env bash
# Protocol A: train on average loss, select best epoch by val accuracy,
# report average + worst-group.  Runs on the GPU given as $1 (default 0).
set -euo pipefail
cd "$(dirname "$0")/.."
GPU="${1:-3}"
OUT=outputs/s3_v5A
mkdir -p "$OUT"

bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/syn_base \
  --set gen.use_per_combo=300 --set train.select_by=acc \
  --set 'runs=[{name: erm},{name: diff},{name: dup},{name: randaug},{name: wronglabel}]'

bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/gen_style300 \
  --set gen.prompt_set=style --set gen.per_combo=300 --set gen.use_per_combo=null \
  --set train.select_by=acc \
  --set 'runs=[{name: diff_style}]'

bash scripts/run_s3.sh "$GPU" --out "$OUT" \
  --set gen.syn_dir=outputs/gen_style300 \
  --set gen.prompt_set=style --set gen.per_combo=300 --set gen.use_per_combo=150 \
  --set train.select_by=acc \
  --set 'runs=[{name: diff_style150}]'

bash scripts/report.sh --root "$OUT"
echo "V5A_MATRIX_DONE"
