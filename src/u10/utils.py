"""Small shared helpers: seeding, logging, config loading, device."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(gpu=None) -> torch.device:
    """Pick the compute device; `gpu` selects a physical card (0-3)."""
    if not torch.cuda.is_available():
        if gpu is not None:
            print("[device] CUDA unavailable, falling back to CPU")
        return torch.device("cpu")
    n = torch.cuda.device_count()
    if gpu is not None:
        if not 0 <= gpu < n:
            raise ValueError(f"--gpu {gpu} out of range (found {n} devices)")
        torch.cuda.set_device(gpu)
        print(f"[device] cuda:{gpu} {torch.cuda.get_device_name(gpu)}")
        return torch.device(f"cuda:{gpu}")
    print(f"[device] cuda:0 {torch.cuda.get_device_name(0)}")
    return torch.device("cuda")


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


class JsonlLogger:
    """Append-only JSONL log; also echoes to stdout."""

    def __init__(self, path):
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self.fh = open(self.path, "a", encoding="utf-8")

    def log(self, **kw):
        kw.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
        self.fh.write(json.dumps(kw, ensure_ascii=False) + "\n")
        self.fh.flush()
        print(json.dumps(kw, ensure_ascii=False))

    def close(self):
        self.fh.close()


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(pairs) -> dict:
    """--set a.b=3 --set c=x  ->  {'a': {'b': 3}, 'c': 'x'}"""
    out = {}
    for item in pairs or []:
        key, _, raw = item.partition("=")
        try:
            val = yaml.safe_load(raw)
        except Exception:
            val = raw
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return out


def add_common_args(parser):
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--set", action="append", default=[], metavar="K=V")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="tiny end-to-end run")
    parser.add_argument("--gpu", type=int, default=None,
                        help="physical GPU index to use (0-3); default: cuda:0")
    return parser


def resolve_config(args, default_yaml: Path) -> dict:
    cfg = load_yaml(default_yaml) if default_yaml and Path(default_yaml).exists() else {}
    if getattr(args, "config", None):
        cfg = deep_update(cfg, load_yaml(args.config))
    return deep_update(cfg, parse_overrides(getattr(args, "set", None)))


