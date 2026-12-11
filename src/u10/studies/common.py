"""Shared helpers for the study scripts."""
import json
from pathlib import Path

from torch.utils.data import DataLoader

from u10.utils import ensure_dir


def loader(ds, batch, shuffle, workers=8, drop_last=False, sampler=None):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle if sampler is None else False,
                      sampler=sampler, num_workers=workers, pin_memory=True,
                      drop_last=drop_last, persistent_workers=workers > 0)


def save_json(path, obj):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def summarize(out_dir, name="summary.json"):
    rows = []
    for p in sorted(Path(out_dir).glob("runs/*.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    save_json(Path(out_dir) / name, rows)
    return rows
