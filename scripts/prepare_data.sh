#!/usr/bin/env bash
# Download + convert Waterbirds into data/waterbirds/*.npy
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec "$PY" "$ROOT/scripts/prepare_data.py" "$@"
