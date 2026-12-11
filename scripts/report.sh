#!/usr/bin/env bash
# Summarise outputs/s3/runs/*.json into outputs/report.md
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec "$PY" "$ROOT/scripts/report.py" "$@"
