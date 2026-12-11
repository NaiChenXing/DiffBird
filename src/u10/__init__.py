"""Unit-10 diffusion-model coursework package.

Everything (data, weights, caches, outputs) lives under the workspace root,
never in the user's home directory.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Keep all third-party caches inside the workspace before transformers /
# datasets / diffusers are imported.
# Force every cache inside the workspace: the cluster shell exports a global
# HF_HOME, and setdefault() would silently write model weights there.
for _var, _sub in (
    ("HF_HOME", ".cache/hf"),
    ("HUGGINGFACE_HUB_CACHE", ".cache/hf/hub"),
    ("HF_DATASETS_CACHE", ".cache/hf/datasets"),
    ("TORCH_HOME", ".cache/torch"),
    ("XDG_CACHE_HOME", ".cache/xdg"),
    ("PIP_CACHE_DIR", ".cache/pip"),
):
    os.environ[_var] = str(ROOT / _sub)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA = Path(os.environ.get("U10_DATA", str(ROOT / "data")))
OUTPUTS = ROOT / "outputs"
CONFIGS = ROOT / "configs"

for _p in (DATA, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)
