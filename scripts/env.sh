#!/usr/bin/env bash
# Shared setup for all entry scripts. Source it: source scripts/env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT

# activate the workspace conda env (no conda init needed)
CONDA_BASE="${CONDA_BASE:-/home/cw/miniconda3}"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$ROOT/.conda"
fi

export HOME="$ROOT/.home"
export PYTHONPATH="$ROOT/src"
export HF_HOME="$ROOT/.cache/hf"
export HUGGINGFACE_HUB_CACHE="$ROOT/.cache/hf/hub"
export HF_DATASETS_CACHE="$ROOT/.cache/hf/datasets"
export TORCH_HOME="$ROOT/.cache/torch"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export TOKENIZERS_PARALLELISM=false
PY="$ROOT/.conda/bin/python"
