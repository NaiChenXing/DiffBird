"""Study 3: break the background-label shortcut in Waterbirds.

Uses SD inpainting (+ SAM masks) to re-render the background with the opposite
place, then trains on real + counterfactual images.  Baselines: ERM, GroupDRO,
JTT.  Metrics: average accuracy and worst-group accuracy on the test split.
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
import torch

from u10 import CONFIGS, OUTPUTS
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
    log.log(event="data", n_train=len(y_tr), groups=np.bincount(g_tr, minlength=4).tolist())

    # ---------------- counterfactual backgrounds --------------------------
    syn_dir = out / "syn"
    per_combo = int(cfg["gen"]["per_combo"])
    expected_n = per_combo * 2
    meta = {}
    if (syn_dir / "syn_meta.json").exists():
        meta = json.loads((syn_dir / "syn_meta.json").read_text(encoding="utf-8"))
    gen_done = ((syn_dir / "syn_x.npy").exists()
                and (syn_dir / "syn_y.npy").exists()
                and meta.get("n") == expected_n)
    if not gen_done and cfg["gen"].get("enabled", True):
        from u10.gen.t2i import generate_counterfactual
        generate_counterfactual(syn_dir, per_combo,
                                model_id=cfg["gen"]["model"],
                                steps=cfg["gen"].get("steps", 25),
                                guidance=cfg["gen"].get("guidance", 7.5),
                                batch=cfg["gen"].get("batch", 8))
    if (syn_dir / "syn_x.npy").exists():
        syn_x = np.load(syn_dir / "syn_x.npy", mmap_mode="r")
        syn_y = np.load(syn_dir / "syn_y.npy")
        syn_p = np.load(syn_dir / "syn_place.npy")
        x_all = np.concatenate([np.asarray(x_tr), np.asarray(syn_x)])
        y_all = np.concatenate([y_tr, syn_y])
        g_all = np.concatenate([g_tr, syn_y.astype(np.int64) * 2 + syn_p])
        n_syn = len(syn_y)
        log.log(event="synth", n=int(n_syn),
                per_combo=per_combo,
                label_counts=np.bincount(syn_y, minlength=2).tolist())
    else:
        x_all, y_all, g_all = np.asarray(x_tr), y_tr, g_tr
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
            elif "diff" in run["name"]:
                X, Y, G, idx = x_all, y_all, g_all, np.arange(len(y_all))
            else:
                X, Y, G, idx = x_all, y_all, g_all, np.arange(n_real)
            w = None
            if run["name"] == "jtt":
                w = jtt_weights(x_all, y_all, g_all, idx, cfg, device, va_loader)
            sampler = None
            if w is not None:
                sampler = torch.utils.data.WeightedRandomSampler(
                    torch.tensor(w, dtype=torch.double), num_samples=len(idx),
                    replacement=True)

            ds = ArrayWithGroups(X, Y, G, make_transforms(224, True), idx)
            tr_loader = loader(ds, cfg["train"]["batch"], True, sampler=sampler, workers=W)

            model = build_model(cfg["train"].get("arch", "resnet50"), 2, 224,
                                pretrained=cfg["train"].get("pretrained", True)).to(device)
            tcfg = dict(cfg["train"], groupdro=use_dro)
            fit(model, tr_loader, va_loader, tcfg, device, num_groups=NUM_GROUPS)

            res = evaluate(model, te_loader, device, num_groups=NUM_GROUPS)
            rec = {"run": run["name"], "seed": seed, "acc": res["acc"],
                   "worst_group": res["worst_group"], "groups": res["groups"]}
            save_json(rpath, rec)
            log.log(event="run_done", run=run["name"], seed=seed,
                    acc=round(res["acc"], 4), worst=round(res["worst_group"], 4))

    rows = summarize(out)
    print_table(rows)


def jtt_weights(x, y, g, idx, cfg, device, va_loader):
    """Just-Train-Twice: up-weight examples the first ERM model gets wrong."""
    from u10.train import build_model
    ds = ArrayWithGroups(x, y, g, make_transforms(224, True), idx)
    tr = loader(ds, cfg["train"]["batch"], True, workers=cfg["train"].get("workers", 8))
    model = build_model("resnet50", 2, 224,
                        pretrained=cfg["train"].get("pretrained", True)).to(device)
    fit(model, tr, va_loader,
        {**cfg["train"], "epochs": cfg["train"].get("jtt_stage1_epochs", 10)},
        device, num_groups=NUM_GROUPS)
    model.eval()
    wrong = np.zeros(len(idx), dtype=bool)
    with torch.no_grad():
        pos = 0
        for i in range(0, len(idx), 128):
            j = idx[i:i + 128]
            xb = torch.from_numpy(np.asarray(x[j])).permute(0, 3, 1, 2).float().div(255)
            xb = (xb - 0.5) / 0.5
            pred = model(xb.to(device)).argmax(1).cpu().numpy()
            wrong[pos:pos + len(j)] = pred != y[j]
            pos += len(j)
    print(f"[jtt] stage-1 error rate {wrong.mean():.3f}")
    w = np.ones(len(idx))
    w[wrong] = cfg["train"].get("jtt_upweight", 3.0)
    return w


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
