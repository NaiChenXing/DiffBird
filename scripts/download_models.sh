#!/usr/bin/env bash
# Pre-fetch SAM + SD-inpainting into the workspace cache
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec "$PY" "$ROOT/scripts/download_models.py" "$@"
