#!/usr/bin/env python
"""Create a tiny fake Waterbirds dataset for the CPU smoke test.

Writes into $U10_DATA (default: <root>/.smoke_data) — never into data/.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SMOKE = Path(os.environ.get("U10_DATA", str(ROOT / ".smoke_data")))


def main():
    rng = np.random.RandomState(0)
    root = SMOKE / "waterbirds"
    root.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", 100), ("val", 40), ("test", 40)):
        y = rng.randint(0, 2, n).astype(np.int16)
        place = rng.randint(0, 2, n).astype(np.int16)
        x = rng.randint(0, 255, (n, 224, 224, 3), dtype=np.uint8)
        np.save(root / f"{split}_x.npy", x)
        np.save(root / f"{split}_y.npy", y)
        np.save(root / f"{split}_place.npy", place)
    (root / "classes.json").write_text(json.dumps(
        {"label": ["landbird", "waterbird"], "place": ["land", "water"]}))
    print(f"[smoke] fake waterbirds written to {root}")


if __name__ == "__main__":
    main()
