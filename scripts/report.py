#!/usr/bin/env python
"""One-stop result report: baselines vs our method vs the dup control.

Reads outputs/<run_dir>/runs/*.json and produces
  - a console table
  - FINAL_REPORT.md (tables + verdicts + ready-to-paste conclusion)
  - fig_compare.png (average accuracy and worst-group, all runs)

Usage:  bash scripts/report.sh --root outputs/s3_v3
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]

for _c in ("Noto Sans CJK SC", "Noto Serif CJK SC", "WenQuanYi Zen Hei",
           "AR PL UMing TW MBE"):
    if _c in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_c]
        break
plt.rcParams["axes.unicode_minus"] = False

# order shown everywhere; (internal name, display, colour)
METHODS = [
    ("erm", "ERM", "#7f8c8d"),
    ("diff", "Diff（base prompt）", "#a9cce3"),
    ("diff_style", "DiffBird（style）", "#1f4e79"),
    ("diff_style150", "DiffBird（style，150/组）", "#5dade2"),
    ("dup", "Dup 对照", "#8e44ad"),
    ("randaug", "RandAug 对照", "#16a085"),
    ("wronglabel", "WrongLabel 对照", "#7f8c8d"),
    ("groupdro", "GroupDRO（组标签）", "#e67e22"),
    ("diff_dro_fix", "DiffBird+DRO-fix", "#7d3c98"),
]
GROUP_NAMES = ["陆鸟/陆地", "陆鸟/水面", "水鸟/陆地", "水鸟/水面"]
LABELLED = {"groupdro", "diff_dro_fix"}   # use group labels at training time


def load_runs(run_dir: Path):
    out = {}
    for p in sorted(run_dir.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(r["run"], []).append(r)
    return out


def stats(rows):
    return {
        "n": len(rows),
        "acc": float(np.mean([r["acc"] for r in rows])),
        "worst": float(np.mean([r["worst_group"] for r in rows])),
        "worst_seeds": [round(r["worst_group"], 4) for r in rows],
        "groups": [float(np.mean([r["groups"][str(i)] for r in rows])) for i in range(4)],
    }


def verdict(diff_worst, dup_worst):
    d = (diff_worst - dup_worst) * 100.0   # percentage points
    if abs(d) < 1.0:
        return ("增益主要来自数据量",
                "Diff 与 Dup 的 worst-group 差距 %.1f pt，在噪声范围内；"
                "反事实内容没有带来可辨识的额外收益。" % d)
    if d > 0:
        return ("反事实内容有额外贡献",
                "Diff 比 Dup 高 %.1f pt，同样样本量下，合成反事实样本优于复制真实样本；"
                "增益不能只用数据量解释。" % d)
    return ("合成数据反而更差",
            "Diff 比 Dup 低 %.1f pt，说明生成的样本引入了噪声或分布偏移。" % (-d))



def fig_groups(runs, present, out):
    S = {k: stats(runs[k]) for k, _, _ in present}
    mat = np.array([S[k]["groups"] for k, _, _ in present])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.55, vmax=1.0, aspect="auto")
    ax.set_xticks(range(4), GROUP_NAMES, fontsize=9)
    ax.set_yticks(range(len(present)), [n for _, n, _ in present], fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]*100:.1f}", ha="center", va="center", fontsize=9)
    ax.set_title("各组精度（%）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = out / "fig_groups.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_samples(out, n=8):
    syn = out / "syn" / "syn_x.npy"
    if not syn.exists():
        return None
    x = np.load(syn, mmap_mode="r")
    y = np.load(out / "syn" / "syn_y.npy")
    p = np.load(out / "syn" / "syn_place.npy")
    n = min(len(x), n * 2)
    rows, cols = int(np.ceil(n / 4)), 4
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.0))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i in range(n):
        ax = axes[i // cols, i % cols]
        ax.imshow(np.asarray(x[i]))
        lab = "水鸟" if y[i] == 1 else "陆鸟"
        pl = "水面" if p[i] == 1 else "陆地"
        ax.set_title(f"{lab}@{pl}", fontsize=9)
        ax.axis("off")
    fig.suptitle("生成的少数组合样本", fontsize=11)
    fig.tight_layout()
    path = out / "fig_samples.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "outputs" / "s3"))
    args = ap.parse_args()
    out = Path(args.root)

    runs = load_runs(out / "runs")
    known = {k for k, _, _ in METHODS}
    extra = [(k, k, "#34495e") for k in sorted(runs) if k not in known]
    present = [(k, n, c) for k, n, c in METHODS if k in runs] + extra
    if not present:
        # probe mode: only generated samples, no training runs yet
        fig = fig_samples(out)
        print(f"[report] no runs under {out / 'runs'}")
        if fig:
            print(f"[report] {fig}")
        return
    S = {k: stats(runs[k]) for k, _, _ in present}
    base = S.get("erm", {}).get("worst", float("nan"))

    # ---------------- console + markdown table -------------------------
    seedsets = {len(v) for v in runs.values()}
    seed_label = (f"{max(seedsets)} 个种子均值" if len(seedsets) == 1
                  else "各 run 种子数见最后一列")
    lines = [f"# {out.name} 结果汇总\n", f"## 1. 总表（{seed_label}）\n",
             "| 组 | 平均精度 | worst-group | Δworst vs ERM | 组0 陆/陆 | 组1 陆/水 | 组2 水/陆 | 组3 水/水 | 种子数 | 用组标签 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    print(f"{'run':12s} {'avg':>7s} {'worst':>7s} {'Δvs ERM':>8s}   groups")
    for k, name, _ in present:
        s = S[k]
        delta = s["worst"] - base
        lines.append(
            f"| {name} | {s['acc']*100:.2f} | {s['worst']*100:.2f} | "
            f"{delta*100:+.1f} | " + " | ".join(f"{g*100:.1f}" for g in s["groups"]) +
            f" | {s['n']} | {'是' if k in LABELLED else '否'} |")
        print(f"{k:12s} {s['acc']*100:7.2f} {s['worst']*100:7.2f} {delta*100:+8.1f}   "
              + " ".join(f"{g*100:.1f}" for g in s["groups"]))

    # ---------------- pairwise comparisons -----------------------------
    def cmp_line(a, b):
        if a not in S or b not in S:
            return None
        d = (S[a]["worst"] - S[b]["worst"]) * 100
        return f"{S[a]['worst']*100:.1f} vs {S[b]['worst']*100:.1f} → **{d:+.1f} pt**"

    diff_runs = [k for k in runs if k.startswith("diff") and "dro" not in k]
    best_diff = (max(diff_runs, key=lambda k: np.mean([r["worst_group"] for r in runs[k]]))
                 if diff_runs else None)

    lines += ["", "## 2. 关键对比（worst-group）", ""]
    print("\n关键对比（worst-group）：")
    md = best_diff or "diff"
    pairs = [(md, "erm", "本方法 vs ERM"),
             (md, "groupdro", "本方法 vs GroupDRO（上界，用组标签）"),
             (md, "dup", "本方法 vs Dup 对照（排除数据量）"),
             (md, "randaug", "本方法 vs RandAug 对照（排除普通增强）"),
             (md, "wronglabel", "本方法 vs WrongLabel 对照（排除随机合成图）")]
    for a, b, label in pairs:
        line = cmp_line(a, b)
        if line:
            lines.append(f"- {label}：{line}")
            print(f"  {label}: {line.replace('**','')}")

    # ---------------- verdict ------------------------------------------
    lines += ["", "## 3. 结论判定", ""]
    if "dup" in S and (best_diff or "diff") in S:
        title, body = verdict(S[best_diff or "diff"]["worst"], S["dup"]["worst"])
        lines += [f"**{title}**", "", body, ""]
        print(f"\n判定：{title}\n  {body}")
    else:
        lines += ["**Dup 对照尚未运行**，暂时无法区分“数据量”与“反事实内容”。", ""]
        print("\n判定：Dup 对照尚未运行")

    # ---------------- figures ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = np.arange(len(present))
    for ax, key, title in ((axes[0], "acc", "平均精度"),
                           (axes[1], "worst", "最差组精度（worst-group）")):
        vals = [S[k][key] * 100 for k, _, _ in present]
        ax.bar(xs, vals, color=[c for _, _, c in present], alpha=0.85)
        for i, (k, _, _) in enumerate(present):
            ax.text(i, vals[i] + 1, f"{vals[i]:.1f}", ha="center", fontsize=9)
            ax.scatter(np.full(S[k]["n"], xs[i]), [v * 100 for v in
                       ([S[k][key]] * S[k]["n"])], color="k", s=14, zorder=3)
        ax.set_xticks(xs, [n for _, n, _ in present], fontsize=7.5, rotation=28,
                      ha="right")
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    if "erm" in S:
        b = S["erm"]["worst"] * 100
        for i, (k, _, _) in enumerate(present):
            axes[1].text(i, 2, f"{(S[k]['worst']*100 - b):+.1f}", ha="center",
                         fontsize=8, color="white", fontweight="bold")
    fig.suptitle("Waterbirds：基线 / 本方法 / 对照", fontsize=11)
    fig.tight_layout()
    fig_path = out / "fig_compare.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # ---------------- write --------------------------------------------
    extra = [fig_groups(runs, present, out), fig_samples(out)]
    lines += ["", "## 4. 产物", "",
              f"- 对比图：`{fig_path}`",
              f"- 分组热图：`{extra[0]}`",
              f"- 生成样本：`{extra[1]}`",
              f"- 各 run 明细：`{out / 'runs'}`"]
    md = out / "FINAL_REPORT.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[report] {md}\n[report] {fig_path}")


if __name__ == "__main__":
    main()
