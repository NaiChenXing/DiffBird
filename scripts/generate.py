#!/usr/bin/env python
"""Generate a counterfactual image set into a directory.

Examples:
    python scripts/generate.py --prompt-set style --per-combo 1500 --out outputs/gen_style
    python scripts/generate.py --prompt-set majority --per-combo 1500 --out outputs/gen_majority
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import u10  # noqa: F401  (cache isolation)

from u10.gen.t2i import PROMPT_SETS, generate_counterfactual
from u10.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-set", default="base", choices=sorted(PROMPT_SETS))
    ap.add_argument("--per-combo", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    args = ap.parse_args()

    device = get_device(args.gpu)
    generate_counterfactual(args.out, args.per_combo, model_id=args.model,
                            steps=args.steps, guidance=args.guidance,
                            seed=args.seed, device=device, batch=args.batch,
                            prompt_set=args.prompt_set)


if __name__ == "__main__":
    main()
