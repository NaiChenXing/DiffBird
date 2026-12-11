#!/usr/bin/env python
"""Download + convert the Waterbirds dataset into npy arrays under data/."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from u10.data import prepare_waterbirds

    print("[data] waterbirds")
    prepare_waterbirds(args.force)
    print("[data] done")


if __name__ == "__main__":
    main()
