"""DiffBird: counterfactual augmentation for background spurious correlations.

Samples for the two rare combinations (waterbird@land, landbird@water) are
generated with Stable Diffusion (text-to-image), mixed with the real training
set, and used to train a ResNet-50.  Baselines and controls: ERM, Dup (real
duplicates), RandAug (classic augmentation), WrongLabel (flipped labels),
GroupDRO (uses group labels) and DiffBird+DRO-fix.  Metrics: average accuracy
and worst-group accuracy on the test split.
"""
import argparse
import json
import sys
from pathlib import Path

# Allow `python src/u10/studies/s3_spurious.py` without PYTHONPATH.
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np

from u10 import CONFIGS, OUTPUTS, ROOT
from u10.data import ArrayWithGroups, load_waterbirds, prepare_waterbirds
from u10.studies.common import loader, save_json, summarize
from u10.train import build_model, evaluate, fit, make_transforms
from u10.utils import (JsonlLogger, add_common_args, ensure_dir, get_device,
                       resolve_config, seed_all)

NUM_GROUPS = 4


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    cfg = resolve_config(args, CONFIGS / "s3.yaml")
    smoke = args.smoke
    seed_all(0)
    device = get_device(args.gpu)
    out = ensure_dir(Path(args.out) if args.out else OUTPUTS / "s3")
    log = JsonlLogger(out / "log.jsonl")

    prepare_waterbirds()
    x_tr, y_tr, p_tr, g_tr = load_waterbirds("train")
    x_va, y_va, _, g_va = load_waterbirds("val")
    x_te, y_te, _, g_te = load_waterbirds("test")
    if smoke:
        x_tr, y_tr, g_tr, p_tr = x_tr[:200], y_tr[:200], g_tr[:200], p_tr[:200]
        x_va, y_va, g_va = x_va[:100], y_va[:100], g_va[:100]
        x_te, y_te, g_te = x_te[:100], y_te[:100], g_te[:100]
        cfg["train"]["epochs"] = 1
        cfg["train"]["batch"] = 16
        cfg["train"]["workers"] = 0
        cfg["train"]["pretrained"] = False
        cfg["gen"]["enabled"] = False
        cfg["gen"]["syn_dir"] = str(out / "syn")   # smoke: no real synthetic set
    log.log(event="data", n_train=len(y_tr), groups=np.bincount(g_tr, minlength=4).tolist())

    # ---------------- counterfactual samples ---------------------------------
    syn_dir = Path(cfg["gen"].get("syn_dir", "")) if cfg["gen"].get("syn_dir") else out / "syn"
    if not syn_dir.is_absolute():
        syn_dir = ROOT / syn_dir
    per_combo = int(cfg["gen"]["per_combo"])
    use_per = cfg["gen"].get("use_per_combo")
    prompt_set = cfg["gen"].get("prompt_set", "base")
    include = cfg["gen"].get("include", "both")
    expected_n = per_combo * 2
    meta = {}
    if (syn_dir / "syn_meta.json").exists():
        meta = json.loads((syn_dir / "syn_meta.json").read_text(encoding="utf-8"))
    gen_done = ((syn_dir / "syn_x.npy").exists()
                and (syn_dir / "syn_y.npy").exists()
                and meta.get("n") == expected_n
                and meta.get("prompt_set", "base") == prompt_set)
    if not gen_done and cfg["gen"].get("enabled", True):
        from u10.gen.t2i import generate_counterfactual
        generate_counterfactual(syn_dir, per_combo,
                                model_id=cfg["gen"]["model"],
                                steps=cfg["gen"].get("steps", 25),
                                guidance=cfg["gen"].get("guidance", 7.5),
                                batch=cfg["gen"].get("batch", 8),
                                prompt_set=prompt_set)
    if (syn_dir / "syn_x.npy").exists():
        syn_x = np.load(syn_dir / "syn_x.npy", mmap_mode="r")
        syn_y = np.load(syn_dir / "syn_y.npy")
        syn_p = np.load(syn_dir / "syn_place.npy")
        if include == "g2":
            keep = (syn_y == 1) & (syn_p == 0)
        elif include == "g1":
            keep = (syn_y == 0) & (syn_p == 1)
        else:
            keep = np.ones(len(syn_y), dtype=bool)
        idxs = np.where(keep)[0]
        if use_per is not None:
            k = int(use_per)
            picked = []
            for (lab, pl) in ((1, 0), (0, 1)):
                c = np.where(keep & (syn_y == lab) & (syn_p == pl))[0][:k]
                picked.append(c)
            idxs = np.concatenate(picked)
        syn_x = np.asarray(syn_x)[idxs]
        syn_y = syn_y[idxs]
        syn_p = syn_p[idxs]
        x_all = np.concatenate([np.asarray(x_tr), syn_x])
        y_all = np.concatenate([y_tr, syn_y])
        g_all = np.concatenate([g_tr, syn_y.astype(np.int64) * 2 + syn_p])
        g_all_off = None
        if any(r["name"] == "diff_dro_fix" for r in cfg["runs"]):
            g_all_off = np.concatenate([g_tr,
                (syn_y.astype(np.int64) * 2 + syn_p) + 4])
        n_syn = len(syn_y)
        log.log(event="synth", n=int(n_syn), per_combo=per_combo,
                use_per_combo=use_per, include=include, prompt_set=prompt_set,
                label_counts=np.bincount(syn_y, minlength=2).tolist())
    else:
        x_all, y_all, g_all = np.asarray(x_tr), y_tr, g_tr
        syn_x = syn_y = syn_p = None
        g_all_off = None
        n_syn = 0
    n_real = len(y_tr)
    cfg["train"]["num_groups"] = NUM_GROUPS
    W = cfg["train"].get("workers", 8)
    log.log(event="augmented", n_real=n_real, n_syn=n_syn)

    # control: same extra sample count as the synthetic set, but real duplicates
    dup_rng = np.random.RandomState(0)
    n_dup = int(n_syn) if n_syn else (50 if smoke else 3000)
    dup_sel = dup_rng.choice(n_real, size=n_dup, replace=True)
    x_dup = np.concatenate([np.asarray(x_tr), np.asarray(x_tr)[dup_sel]])
    y_dup = np.concatenate([y_tr, y_tr[dup_sel]])
    g_dup = np.concatenate([g_tr, g_tr[dup_sel]])

    # control: same extra volume, but classic augmentation of real images
    x_ra = y_ra = g_ra = None
    if any("randaug" in r["name"] for r in cfg["runs"]):
        from torchvision import transforms as TT
        from PIL import Image
        tf = TT.Compose([TT.RandAugment(num_ops=2, magnitude=9)])
        aug = np.stack([np.asarray(tf(Image.fromarray(np.asarray(x_tr[i]))))
                        for i in dup_sel]).astype(np.uint8)
        x_ra = np.concatenate([np.asarray(x_tr), aug])
        y_ra = np.concatenate([y_tr, y_tr[dup_sel]])
        g_ra = np.concatenate([g_tr, g_tr[dup_sel]])

    # control: same synthetic images, labels flipped
    x_wl = y_wl = g_wl = None
    if any("wronglabel" in r["name"] for r in cfg["runs"]) and syn_x is not None:
        x_wl = x_all
        y_wl = np.concatenate([y_tr, 1 - syn_y])
        g_wl = np.concatenate([g_tr, (1 - syn_y).astype(np.int64) * 2 + syn_p])

    va = ArrayWithGroups(x_va, y_va, g_va, make_transforms(224, False))
    te = ArrayWithGroups(x_te, y_te, g_te, make_transforms(224, False))
    va_loader = loader(va, 128, False, workers=W)
    te_loader = loader(te, 128, False, workers=W)

    for run in cfg["runs"]:
        for seed in cfg["train"].get("seeds", [0]):
            if smoke and seed > 0:
                continue
            tag = f"{run['name']}_s{seed}"
            rpath = out / "runs" / f"{tag}.json"
            if rpath.exists():
                continue
            seed_all(seed)
            log.log(event="run_start", run=run["name"], seed=seed)

            use_dro = "dro" in run["name"]
            if run["name"] == "dup":
                X, Y, G, idx = x_dup, y_dup, g_dup, np.arange(len(y_dup))
            elif "randaug" in run["name"] and x_ra is not None:
                X, Y, G, idx = x_ra, y_ra, g_ra, np.arange(len(y_ra))
            elif "wronglabel" in run["name"] and x_wl is not None:
                X, Y, G, idx = x_wl, y_wl, g_wl, np.arange(len(y_wl))
            elif run["name"] == "diff_dro_fix" and g_all_off is not None:
                X, Y, G, idx = x_all, y_all, g_all_off, np.arange(len(y_all))
            elif "diff" in run["name"]:
                X, Y, G, idx = x_all, y_all, g_all, np.arange(len(y_all))
            else:
                X, Y, G, idx = x_all, y_all, g_all, np.arange(n_real)
            ds = ArrayWithGroups(X, Y, G, make_transforms(224, True), idx)
            tr_loader = loader(ds, cfg["train"]["batch"], True, workers=W)

            model = build_model(cfg["train"].get("arch", "resnet50"), 2, 224,
                                pretrained=cfg["train"].get("pretrained", True)).to(device)
            tcfg = dict(cfg["train"], groupdro=use_dro)
            ng = NUM_GROUPS
            if run["name"] == "diff_dro_fix":
                tcfg["num_real_groups"] = NUM_GROUPS
                ng = NUM_GROUPS * 2
            fit_out = fit(model, tr_loader, va_loader, tcfg, device, num_groups=ng)

            res = evaluate(model, te_loader, device, num_groups=NUM_GROUPS, return_logits=True)
            ensure_dir(out / "preds")
            np.savez(out / "preds" / f"{tag}.npz", y=res["y"], pred=res["pred"],
                     group=res["group"])
            rec = {"run": run["name"], "seed": seed, "acc": res["acc"],
                   "worst_group": res["worst_group"], "groups": res["groups"],
                   "best_epoch": fit_out.get("best_epoch")}
            if "dro_q" in fit_out:
                rec["dro_q"] = fit_out["dro_q"]
            save_json(rpath, rec)
            log.log(event="run_done", run=run["name"], seed=seed,
                    acc=round(res["acc"], 4), worst=round(res["worst_group"], 4))

    rows = summarize(out)
    print_table(rows)


def print_table(rows):
    by = {}
    for r in rows:
        by.setdefault(r["run"], []).append(r)
    print("\n=== study 3 (waterbirds) ===")
    print(f"{'run':10s} {'avg acc':>9s} {'worst-group':>12s}")
    for k, v in sorted(by.items()):
        print(f"{k:10s} {np.mean([x['acc'] for x in v]):9.4f} "
              f"{np.mean([x['worst_group'] for x in v]):12.4f}")


if __name__ == "__main__":
    main()
