#!/usr/bin/env bash
# Run study 3.  Usage:
#   bash scripts/run_s3.sh              # cuda:0
#   bash scripts/run_s3.sh 2            # cuda:2
#   bash scripts/run_s3.sh 2 --set gen.limit=200
#   bash scripts/run_s3.sh --gpu 3      # same as above, explicit flag
set -euo pipefail
source "$(dirname "$0")/env.sh"

GPU_ARGS=()
if [[ "${1:-}" =~ ^[0-3]$ ]]; then
  GPU_ARGS=(--gpu "$1")
  shift
fi

exec "$PY" "$ROOT/src/u10/studies/s3_spurious.py" \
  --config "$ROOT/configs/s3.yaml" "${GPU_ARGS[@]}" "$@"
