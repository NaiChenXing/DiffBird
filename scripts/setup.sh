#!/usr/bin/env bash
# One-time bootstrap: create the workspace conda env (.conda) and install deps.
# Daily usage does not need this file — run the python entry points directly:
#   ./.conda/bin/python src/u10/studies/s3_spurious.py --gpu 1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export HOME="$ROOT/.home"
export CONDA_PKGS_DIRS="$ROOT/.cache/conda-pkgs"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
CONDA="${CONDA:-$(command -v conda || echo /home/cw/miniconda3/bin/conda)}"

if [ ! -x "$ROOT/.conda/bin/python" ]; then
  "$CONDA" create -y -p "$ROOT/.conda" python=3.13 pip \
    --override-channels -c conda-forge
fi

"$ROOT/.conda/bin/pip" install -q --upgrade pip wheel setuptools
"$ROOT/.conda/bin/pip" install -q --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0
"$ROOT/.conda/bin/pip" install -q -r "$ROOT/requirements.txt"

"$ROOT/.conda/bin/python" -c \
  "import torch; print('[setup]', torch.__version__, 'cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count())"
