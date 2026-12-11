#!/usr/bin/env python
"""Pre-fetch the text-to-image model into the workspace cache (optional)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import u10  # noqa: F401  (redirects HF caches into the workspace)

import torch
from diffusers import AutoPipelineForText2Image

AutoPipelineForText2Image.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16, variant="fp16",
    safety_checker=None, requires_safety_checker=False)
print("[models] cached")
