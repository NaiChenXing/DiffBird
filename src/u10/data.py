"""Waterbirds dataset: download, convert to npy arrays, torch wrappers.

Images are stored as uint8 (N, 224, 224, 3) + label/place arrays so that
training does not depend on the `datasets` library or on image decoding.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from u10 import DATA


def _save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def _convert_split(ds, x_path, y_path, size=224):
    n = len(ds)
    x = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    y = np.zeros(n, dtype=np.int16)
    place = np.zeros(n, dtype=np.int16)
    for i in range(n):
        ex = ds[i]
        img = ex["image"].convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), Image.BICUBIC)
        x[i] = np.asarray(img)
        y[i] = int(ex["label"])
        place[i] = int(ex["place"])
    x.flush()
    np.save(y_path, y)
    np.save(Path(y_path).with_name(Path(y_path).name.replace("_y.npy", "_place.npy")), place)
    return n


def prepare_waterbirds(force=False):
    from datasets import load_dataset

    root = DATA / "waterbirds"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "train_x.npy").exists() and (root / "classes.json").exists() and not force:
        return root

    ds = load_dataset("grodino/waterbirds")
    for split, name in (("train", "train"), ("validation", "val"), ("test", "test")):
        _convert_split(ds[split], root / f"{name}_x.npy", root / f"{name}_y.npy")
    _save_json(root / "classes.json", {"label": ["landbird", "waterbird"],
                                       "place": ["land", "water"]})
    return root


def load_waterbirds(split="train"):
    root = DATA / "waterbirds"
    x = np.load(root / f"{split}_x.npy", mmap_mode="r")
    y = np.load(root / f"{split}_y.npy")
    place = np.load(root / f"{split}_place.npy")
    group = y.astype(np.int64) * 2 + place.astype(np.int64)   # 4 groups
    return x, y, place, group


class ArrayDataset(Dataset):
    def __init__(self, x, y, transform=None, indices=None):
        self.x = x
        self.y = y
        self.transform = transform
        self.indices = np.arange(len(y)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        img = Image.fromarray(np.asarray(self.x[j]))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.y[j])


class ArrayWithGroups(ArrayDataset):
    """Same as ArrayDataset but also returns the group id (for GroupDRO)."""

    def __init__(self, x, y, group, transform=None, indices=None):
        super().__init__(x, y, transform, indices)
        self.group = group

    def __getitem__(self, i):
        j = self.indices[i]
        img = Image.fromarray(np.asarray(self.x[j]))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.y[j]), int(self.group[j])
