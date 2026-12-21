#!/usr/bin/env python
"""Paired significance test (McNemar) between runs using saved predictions."""
import argparse
import json
from pathlib import Path

import math
import numpy as np


def binom_p(k, n):
    """Two-sided exact binomial p-value for k of n with p=0.5."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def mcnemar(y, a, b):
    ya = (a == y)
    yb = (b == y)
    n01 = int(np.sum(~ya & yb))
    n10 = int(np.sum(ya & ~yb))
    return n01, n10, binom_p(n01, n01 + n10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/s3_v3")
    ap.add_argument("--pair", action="append", default=[],
                    help="A:B, e.g. diff:erm (repeatable)")
    args = ap.parse_args()
    root = Path(args.root)
    pairs = [p.split(":") for p in args.pair] or [["diff", "erm"], ["diff", "dup"]]

    for a, b in pairs:
        b01 = b10 = 0
        for pa in sorted((root / "preds").glob(f"{a}_s*.npz")):
            seed = pa.stem.split("_s")[-1]
            pb = root / "preds" / f"{b}_s{seed}.npz"
            if not pb.exists():
                continue
            da = np.load(pa)
            db = np.load(pb)
            n01, n10, p = mcnemar(da["y"], da["pred"], db["pred"])
            b01 += n01
            b10 += n10
            print(f"{a} vs {b} seed {seed}: n10={n10} n01={n01} p={p:.3g}")
        if b01 + b10:
            p_pool = binom_p(b01, b01 + b10)
            print(f"POOLED {a} vs {b}: n10={b10} n01={b01} p={p_pool:.3g}")


if __name__ == "__main__":
    main()
