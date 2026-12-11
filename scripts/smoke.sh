#!/usr/bin/env bash
# CPU smoke test: fake Waterbirds data, diffusion disabled, 1 epoch
set -euo pipefail
source "$(dirname "$0")/env.sh"
export U10_DATA="$ROOT/.smoke_data"
"$PY" "$ROOT/scripts/make_smoke_data.py"
exec bash "$ROOT/scripts/run_s3.sh" 0 --smoke --out "$ROOT/outputs/smoke/s3"
