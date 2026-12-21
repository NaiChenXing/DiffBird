#!/usr/bin/env python
"""Build the final v5 presentation (PPTX)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "final"
FIG = FINAL / "figures"

DARK = RGBColor(0x17, 0x37, 0x5E)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
LIGHT = RGBColor(0xEA, 0xF1, 0xFB)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
TEXT = RGBColor(0x33, 0x33, 0x33)
GREY = RGBColor(0x77, 0x77, 0x77)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1E, 0x7A, 0x46)


def load(d):
    runs = defaultdict(list)
    for p in sorted((ROOT / "outputs" / d / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[r["run"]].append(r)
    return runs


def st(rows):
    return dict(acc=float(np.mean([x["acc"] for x in rows])),
                worst=float(np.mean([x["worst_group"] for x in rows])),
                n=len(rows))


B = {k: st(v) for k, v in load("s3_v5").items()}
_A = load("s3_v5A")
A_KEYS = ("erm", "diff", "dup", "randaug", "wronglabel", "diff_style", "diff_style150")
A = {k: st(v) for k, v in _A.items()} if all(k in _A and len(_A[k]) == 3 for k in A_KEYS) else {}
LAB = {"erm": "ERM", "diff": "Diff（base prompt）", "diff_style": "DiffBird（style）",
       "diff_style150": "DiffBird（style，150/组）", "dup": "Dup 对照",
       "randaug": "RandAug 对照", "wronglabel": "WrongLabel 对照",
       "groupdro": "GroupDRO（组标签）", "diff_dro_fix": "DiffBird+DRO-fix"}
ORDER = ["erm", "diff", "diff_style", "diff_style150", "dup", "randaug", "wronglabel",
         "groupdro", "diff_dro_fix"]
A_ORDER = ["erm", "diff", "diff_style", "diff_style150", "dup", "randaug", "wronglabel"]


def set_font(run, size=16, bold=False, color=TEXT, name="Microsoft YaHei"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", name)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_text(slide, x, y, w, h, items, size=16, color=TEXT, spacing=1.1,
             align=PP_ALIGN.LEFT, anchor=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    if anchor is not None:
        tf.vertical_anchor = anchor
    for i, item in enumerate(items):
        if isinstance(item, str):
            item = {"t": item}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(item.get("after", 7))
        p.line_spacing = spacing
        text = item.get("t", "")
        if item.get("bullet"):
            lvl = item.get("level", 0)
            text = ("• " if lvl == 0 else "– ") + text
        r = p.add_run()
        r.text = text
        set_font(r, item.get("size", size), item.get("bold", False),
                 item.get("color", color))
    return tb


def add_title(slide, title, kicker=None, idx=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.92))
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK
    bar.line.fill.background()
    add_text(slide, 0.45, 0.18, 12.4, 0.6, [{"t": title, "size": 24, "bold": True,
                                          "color": WHITE, "after": 0}])
    if kicker:
        add_text(slide, 0.45, 0.64, 12.4, 0.3, [{"t": kicker, "size": 10, "color":
                                              RGBColor(0xBF, 0xD3, 0xEA), "after": 0}])
    if idx is not None:
        add_text(slide, 12.35, 7.08, 0.6, 0.3, [{"t": str(idx), "size": 9,
                                              "color": GREY, "after": 0}],
                 align=PP_ALIGN.RIGHT)
    add_text(slide, 0.45, 7.08, 6.0, 0.3, [{"t": "DiffBird · Waterbirds · v5", "size": 9,
                                          "color": GREY, "after": 0}])


def add_table(slide, x, y, w, h, headers, rows, font=12, header_font=None,
              highlight=(), col_widths=None, row_h=0.36, header_h=0.42):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    table = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)
    table.rows[0].height = Inches(header_h)
    for i in range(1, len(rows) + 1):
        table.rows[i].height = Inches(row_h)
    for j, hd in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = DARK
        cell.margin_left = cell.margin_right = Inches(0.04)
        tf = cell.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = hd
        set_font(r, header_font or font, True, WHITE)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = (RGBColor(0xD9, 0xE8, 0xF7) if (i - 1) in highlight
                                        else (LIGHT if i % 2 == 0 else WHITE))
            cell.margin_left = cell.margin_right = Inches(0.04)
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(v)
            set_font(r, font, (i - 1) in highlight, TEXT)
    return table


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ================= slide 1: cover =================
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = DARK; bg.line.fill.background()
acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(3.62), Inches(1.5), Inches(0.06))
acc.fill.solid(); acc.fill.fore_color.rgb = ORANGE; acc.line.fill.background()
add_text(s, 0.9, 1.35, 11.5, 0.4, [{"t": "课程大作业 · 第十单元（扩散模型）应用研究",
                                   "size": 16, "color": RGBColor(0xBF, 0xD3, 0xEA)}])
add_text(s, 0.85, 1.85, 11.5, 1.2, [{"t": "DiffBird", "size": 60, "bold": True,
                                    "color": WHITE, "after": 0}])
add_text(s, 0.9, 2.95, 11.8, 0.6, [{"t": "基于扩散模型的反事实数据增强", "size": 28,
                                    "bold": True, "color": WHITE}])
add_text(s, 0.9, 3.85, 11.8, 0.5, [{"t": "利用 Stable Diffusion 生成反事实样本，缓解 Waterbirds 背景虚假相关",
                                    "size": 16, "color": RGBColor(0xD9, 0xE8, 0xF7)}])
add_text(s, 0.9, 6.3, 11.8, 0.4, [{"t": "2026 年 12 月  ·  最终版 v5", "size": 14,
                                    "color": RGBColor(0xBF, 0xD3, 0xEA)}])
add_notes(s, "开场：我们用预训练扩散模型做数据增强，研究对象是 Waterbirds 的背景虚假相关。"
             "汇报约 12–15 分钟，共 15 页。")

# ================= slide 2: problem =================
s = prs.slides.add_slide(BLANK)
add_title(s, "问题：背景捷径让少数群体崩溃", "Waterbirds 的 4 个组与训练集分布", 2)
add_text(s, 0.55, 1.25, 6.4, 5.4, [
    {"t": "任务：区分陆鸟与水鸟；背景为陆地或水面", "bullet": True, "size": 17},
    {"t": "组 = 类别 × 背景；模型容易把背景当成判别依据", "bullet": True, "size": 17},
    {"t": "训练集：水鸟@陆地 仅 56 张，陆鸟@水面 仅 184 张", "bullet": True, "size": 17},
    {"t": "ERM：平均精度 86.2%，但水鸟@陆地 仅 70.0%", "bullet": True, "size": 17},
    {"t": "我们的问题：扩散模型生成反事实样本，能否缓解背景依赖？",
     "bullet": True, "size": 17, "bold": True, "color": DARK},
    {"t": "指标：平均精度 + 最差组精度（worst-group）", "size": 15, "color": GREY, "after": 0},
])
add_table(s, 7.45, 1.45, 5.2, 3.2, ["组", "训练", "测试"], [
    ["陆鸟 / 陆地", "3,498", "2,255"],
    ["陆鸟 / 水面", "184", "2,255"],
    ["水鸟 / 陆地", "56", "642"],
    ["水鸟 / 水面", "1,057", "642"],
], font=13, highlight=(2,), row_h=0.55, header_h=0.45)
add_text(s, 7.45, 5.0, 5.2, 1.0, [
    {"t": "G2：水鸟@陆地", "size": 14, "bold": True, "color": ORANGE},
    {"t": "训练 56 张、测试 642 张；ERM 最差组即来自这里。", "size": 12, "color": GREY,
     "after": 0},
])
add_notes(s, "背景：Waterbirds 由 CUB 鸟图贴 Places 背景合成，4 个组。训练集水鸟@陆地只有 56 张。"
             "ERM 平均 86% 但 G2 70%，说明存在背景捷径。")

# ================= slide 3: method =================
s = prs.slides.add_slide(BLANK)
add_title(s, "方法：DiffBird 四步流程", "Diffusion-generated counterfactual birds", 3)
steps = [
    ("① Prompt", "物种 + 背景 + 风格\n+ 互斥负向词"),
    ("② SD 1.5", "25 步，CFG 7.5\n512×512 → 224×224"),
    ("③ 反事实样本", "水鸟@陆地\n陆鸟@水面\n300/组，共 600 张"),
    ("④ 训练与评估", "4,795 真实 + 600 合成\nResNet-50 × 3 种子"),
]
x0, y0, bw, bh, gap = 0.55, 1.45, 2.75, 1.65, 0.42
for i, (t, d) in enumerate(steps):
    x = x0 + i * (bw + gap)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y0),
                             Inches(bw), Inches(bh))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT if i < 3 else RGBColor(0xDD, 0xE8, 0xF4)
    box.line.color.rgb = BLUE; box.line.width = Pt(1.2)
    add_text(s, x + 0.15, y0 + 0.15, bw - 0.3, bh - 0.3, [
        {"t": t, "size": 16, "bold": True, "color": DARK, "after": 4},
        {"t": d.replace("\n", "\n"), "size": 12, "color": TEXT, "after": 0},
    ], spacing=1.05)
    if i < 3:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.06),
                                Inches(y0 + bh / 2 - 0.16), Inches(gap - 0.12), Inches(0.32))
        ar.fill.solid(); ar.fill.fore_color.rgb = ORANGE; ar.line.fill.background()
add_text(s, 0.55, 3.55, 12.2, 3.1, [
    {"t": "直接文生图：不需要分割 / 检测 / 图像对齐", "bullet": True, "size": 17},
    {"t": "两种组合各生成 300 张；合成样本占训练集 12.5%", "bullet": True, "size": 17},
    {"t": "训练期不使用组标签；对照组：Dup / RandAug / WrongLabel / GroupDRO",
     "bullet": True, "size": 17},
    {"t": "评测：平均精度、最差组精度、四组精度；3 种子 + 配对 McNemar",
     "bullet": True, "size": 17},
    {"t": "最终版关键：prompt 对齐数据分布（下一页）", "size": 15, "bold": True,
     "color": ORANGE, "after": 0},
])
add_notes(s, "方法四步。强调我们不用分割，直接文生图；600 张合成只占 12.5%。"
             "对照组的设计是为了回答“增益是否来自扩散生成的内容”。")

# ================= slide 4: prompt =================
s = prs.slides.add_slide(BLANK)
add_title(s, "关键改进：把 prompt 对齐到真实分布", "base prompt vs style prompt", 4)
s.shapes.add_picture(str(FIG / "fig_samples.png"), Inches(0.45), Inches(1.1), height=Inches(5.9))
add_text(s, 6.95, 1.2, 5.9, 5.4, [
    {"t": "base prompt（v3/v4）", "size": 15, "bold": True, "color": BLUE, "after": 2},
    {"t": "通用 “a waterbird / a landbird…” → 物种单一、画面干净、背景易泄漏", "size": 13,
     "color": TEXT, "after": 10},
    {"t": "style prompt（v5）", "size": 15, "bold": True, "color": GREEN, "after": 2},
    {"t": "6 个物种轮换（duck/gull/heron…；sparrow/finch/warbler…）", "size": 13},
    {"t": "低分辨率、杂乱背景等风格词", "size": 13},
    {"t": "组合专属负向词：排除相反背景 + studio/clean/bokeh", "size": 13, "after": 10},
    {"t": "结果：base 69.26 → style 73.02（+3.8 pt）", "size": 16, "bold": True,
     "color": ORANGE},
], spacing=1.15)
add_notes(s, "这是 v5 的主要改动。base 生成的鸟类型单一、太干净，和 CUB 分布差距大。"
             "style 加了物种名、低分辨率/杂乱风格和互斥负向词。最差组从 69.3 提到 73.0。")

# ================= slide 5: experiment design =================
s = prs.slides.add_slide(BLANK)
add_title(s, "实验矩阵：每个替代解释都有对照", "3 seeds；B 协议 = ImageNet 归一化 + val_worst_group 选模", 5)
add_table(s, 0.5, 1.2, 12.35, 5.0, ["方法", "额外数据", "作用"], [
    ["ERM", "无", "标准基线"],
    ["Diff（base）", "600 张 base 合成图", "prompt 消融"],
    ["DiffBird（style）", "600 张 style 合成图", "本方法"],
    ["DiffBird（style，150/组）", "300 张 style 合成图", "比例消融"],
    ["Dup 对照", "600 张真实图复制", "排除数据量"],
    ["RandAug 对照", "600 张真实图做 RandAugment", "排除普通增强"],
    ["WrongLabel 对照", "600 张 base 合成图，标签翻转", "排除“任意合成图”；检验语义对应"],
    ["GroupDRO", "无（用训练组标签）", "上界基线"],
    ["DiffBird + DRO-fix", "600 张 base 合成图 + 组权重修正", "检验 DRO 与合成数据交互"],
], font=12, highlight=(2,), row_h=0.47, header_h=0.4)
add_text(s, 0.5, 6.35, 12.3, 0.5, [
    {"t": "协议 A：只按 val_acc 选模（训练+选模全程不用组标签）；所有 run 保存测试集预测。",
     "size": 12, "color": GREY, "after": 0},
])
add_notes(s, "每个对照只改变‘额外样本’的内容：Dup 血量、RandAug 血增强、WrongLabel 血标签。"
             "B 协议用 val worst-group 选模；A 协议不用组标签，用作敏感性分析。")

# ================= slide 6: version evolution =================
s = prs.slides.add_slide(BLANK)
add_title(s, "迭代：v3 的 +5.5 是弱基线红利，v5 才找到正确方向", "从局部重绘到领域对齐 prompt", 6)
add_table(s, 0.8, 1.35, 11.7, 2.6, ["版本", "关键设置", "ERM worst", "Diff worst", "差值"], [
    ["v3", "文生图 base，2 种子，val_acc 选模，0.5 归一化", "61.21", "66.67", "+5.5"],
    ["v4", "ImageNet 归一化 + val_worst_group 选模 + 3 种子", "70.04", "69.16", "-0.9"],
    ["v5", "v4 校准 + style prompt + 归因对照 + DRO 修正", "70.04", "73.02", "+3.0"],
], font=13, highlight=(2,), row_h=0.58, header_h=0.45)
add_text(s, 0.8, 4.35, 11.9, 2.4, [
    {"t": "v1/v2：SAM 分割 + inpainting 重绘背景，质量差、样本少，放弃", "bullet": True, "size": 15},
    {"t": "v3：改为文生图直出；但归一化与预训练权重不匹配、按平均精度选模，基线被削弱",
     "bullet": True, "size": 15},
    {"t": "v4：修正归一化与选模，基线从 61.2 涨到 70.0，原增益消失", "bullet": True, "size": 15},
    {"t": "v5：不再“调弱基线”，而是把 prompt 对齐真实分布 → 真实、可归因的 +3.0",
     "bullet": True, "size": 15, "bold": True, "color": DARK},
], spacing=1.15)
add_notes(s, "这一步很重要：v3 的 +5.5 来自弱基线（0.5 归一化 + 平均选模），v4 校准后消失。"
             "v5 的 +3.0 是在同样校准的基线上得到的，并配合对照，所以可信。")

# ================= slide 7: main results =================
s = prs.slides.add_slide(BLANK)
add_title(s, "主结果：最差组 +3.0 pt，优于三类对照", "B 协议，3 种子均值（%）", 7)
rows = []
for k in ORDER:
    if k in B:
        rows.append([LAB[k], f"{B[k]['acc']*100:.2f}", f"{B[k]['worst']*100:.2f}"])
add_table(s, 1.6, 1.15, 10.1, 5.1, ["方法", "平均精度", "worst-group"], rows,
          font=13, highlight=(2,), row_h=0.44, header_h=0.42)
add_text(s, 1.6, 6.35, 10.2, 0.6, [
    {"t": "DiffBird（style）vs ERM +3.0 ｜ vs Dup +2.6 ｜ vs RandAug +2.4  ｜  WrongLabel 63.3",
     "size": 14, "bold": True, "color": DARK, "after": 0},
])
add_notes(s, "主表。DiffBird style 73.02；ERM 70.04；Dup 70.46；RandAug 70.66；WrongLabel 63.29。"
             "GroupDRO 83.83 仍是最强，但用组标签。DRO-fix 80.06。")

# ================= slide 8: compare figure =================
s = prs.slides.add_slide(BLANK)
add_title(s, "结果一览：平均精度与最差组精度", "黑点为 3 个 seed 各自结果", 8)
s.shapes.add_picture(str(FIG / "fig_compare.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))
add_text(s, 0.45, 6.45, 12.4, 0.5, [
    {"t": "DiffBird（style）在最差组上明显高于所有不用组标签的对照；平均精度与 ERM 相当或更高。",
     "size": 13, "color": TEXT, "after": 0},
])
add_notes(s, "左图平均精度，右图最差组。最差组的亮点是 DiffBird style 73.0；"
             "平均精度最高的是 GroupDRO，但它是上界。")

# ================= slide 9: groups + significance =================
s = prs.slides.add_slide(BLANK)
add_title(s, "分组分析与显著性", "增益集中在 G2（水鸟/陆地）", 9)
s.shapes.add_picture(str(FIG / "fig_groups.png"), Inches(0.45), Inches(1.25), width=Inches(7.1))
add_text(s, 7.75, 1.3, 5.1, 5.4, [
    {"t": "组精度", "size": 15, "bold": True, "color": DARK, "after": 2},
    {"t": "G2：73.9% vs ERM 70.0%（+3.9）", "bullet": True, "size": 14},
    {"t": "G1：76.7% vs 75.0%（+1.7）", "bullet": True, "size": 14},
    {"t": "G0/G3 基本不变（~99% / ~95%）", "bullet": True, "size": 14, "after": 10},
    {"t": "G2 配对 McNemar（逐种子）", "size": 15, "bold": True, "color": DARK, "after": 2},
    {"t": "vs RandAug：3/3 种子 p < 0.01", "bullet": True, "size": 14},
    {"t": "vs ERM / Dup：2/3 种子 p < 1e-4，1 个 p ≈ 0.08–0.09", "bullet": True, "size": 14},
    {"t": "vs WrongLabel：3/3 种子 p < 1e-10", "bullet": True, "size": 14},
], spacing=1.15)
add_notes(s, "分组热图显示增益主要在 G2 和 G1，多数组合不变。右边是 G2 上的逐种子 McNemar。"
             "G2 只有 642 张，所以显著性并不算特别强；我们如实报告。")

# ================= slide 10: attribution =================
s = prs.slides.add_slide(BLANK)
add_title(s, "归因：为什么不是“只是多了图”", "对照实验排除替代解释", 10)
cards = [
    ("Dup / RandAug", "70.46 / 70.66", "与 ERM（70.04）几乎一样\n数据量、普通增强都不够", BLUE),
    ("WrongLabel", "63.29", "同样的图，标签翻转就崩\n内容与标签的对应很关键", ORANGE),
    ("base prompt", "69.26", "通用 prompt 无效\nstyle 才把最差组拉到 73.02", GREEN),
]
for i, (t, num, d, c) in enumerate(cards):
    x = 0.55 + i * 4.15
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.4),
                             Inches(3.85), Inches(2.5))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = c
    add_text(s, x + 0.25, 1.55, 3.35, 2.2, [
        {"t": t, "size": 17, "bold": True, "color": c, "after": 2},
        {"t": num, "size": 34, "bold": True, "color": DARK, "after": 4},
        {"t": d, "size": 12.5, "color": TEXT, "after": 0},
    ], spacing=1.05)
add_text(s, 0.55, 4.35, 12.2, 2.0, [
    {"t": "对比链：", "size": 17, "bold": True, "color": DARK, "after": 4},
    {"t": "只有 DiffBird（style）在“同量、增强、随机合成、通用 prompt”四个替代解释下都保持优势。",
     "size": 17},
    {"t": "增益更可能来自：分布对齐 + 语义对应的反事实生成。", "size": 17, "bold": True,
     "color": DARK},
    {"t": "注意：对照组使用的是 base 合成集；style 的翻转标签对照尚未运行（见局限）。",
     "size": 12, "color": GREY, "after": 0},
], spacing=1.15)
add_notes(s, "三类对照分别排除数据量、普通增强、任意合成。WrongLabel 用同样图片翻转标签，掉到 63.3，"
             "说明标签与内容对应很重要。base prompt 69.3 说明领域对齐重要。")

# ================= slide 11: ablations + DRO =================
s = prs.slides.add_slide(BLANK)
add_title(s, "消融与 DRO 修正", "prompt、比例、组权重稀释", 11)
add_text(s, 0.55, 1.2, 5.9, 5.4, [
    {"t": "消融", "size": 17, "bold": True, "color": DARK, "after": 3},
    {"t": "prompt：base 69.26 → style 73.02（+3.8）", "bullet": True, "size": 15},
    {"t": "比例：300/组 73.02 vs 150/组 72.59（差异在噪声内）", "bullet": True, "size": 15},
    {"t": "平均精度取舍：base 87.75 / style 87.21", "bullet": True, "size": 15, "after": 14},
    {"t": "DRO 修正", "size": 17, "bold": True, "color": DARK, "after": 3},
    {"t": "GroupDRO（组标签）：83.83", "bullet": True, "size": 15},
    {"t": "未修正的 Diff+DRO（v4）：70.35", "bullet": True, "size": 15},
    {"t": "DiffBird+DRO-fix：80.06（+9.7）", "bullet": True, "size": 15},
    {"t": "机制：合成样本只进梯度，不更新组权重 q", "size": 13, "color": GREY, "bullet": True},
], spacing=1.15)
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.1), Inches(1.35), Inches(5.65), Inches(4.9))
box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0xEE, 0xF4, 0xEC); box.line.color.rgb = GREEN
add_text(s, 7.4, 1.6, 5.05, 4.4, [
    {"t": "最差组精度", "size": 16, "bold": True, "color": DARK, "after": 6},
    {"t": "GROUP-DRO 83.83", "size": 22, "bold": True, "color": ORANGE, "after": 6},
    {"t": "DIFFBIRD+DRO-FIX 80.06", "size": 22, "bold": True, "color": GREEN, "after": 6},
    {"t": "DIFF+DRO (v4) 70.35", "size": 18, "color": GREY, "after": 12},
    {"t": "修正组权重稀释后，合成数据在强基线之上带来 +9.7 pt；"
          "但仍低于纯 GroupDRO。", "size": 13.5, "color": TEXT, "after": 0},
], spacing=1.15)
add_notes(s, "消融：style 是主贡献，比例 150 和 300 差在噪声内。DRO 修正：只用真实样本更新 q，"
             "Diff+DRO 从 70.35 到 80.06，证明稀释机制，但仍低于 GroupDRO 83.83。")

# ================= slide 12: protocol A =================
if A:
    s = prs.slides.add_slide(BLANK)
    add_title(s, "选模协议敏感性：A 协议（全程不用组标签）", "只按 val_acc 选模；训练与选模都不看组标签", 12)
    rows = []
    for k in A_ORDER:
        if k in A:
            rows.append([LAB[k], f"{A[k]['acc']*100:.2f}", f"{A[k]['worst']*100:.2f}"])
    add_table(s, 0.55, 1.2, 7.4, 4.8, ["方法", "平均精度", "worst-group"], rows,
              font=12.5, highlight=(2,), row_h=0.46, header_h=0.42)
    add_text(s, 8.3, 1.3, 4.6, 5.4, [
        {"t": "对比 B 协议", "size": 15, "bold": True, "color": DARK, "after": 2},
        {"t": "A 下所有方法最差组更低：不再用最差组挑 epoch", "bullet": True, "size": 13},
        {"t": f"ERM：{A['erm']['worst']*100:.1f}（B：{B['erm']['worst']*100:.1f}）", "bullet": True, "size": 13},
        {"t": "Diff base 与 Dup 仍接近，但 style 变体更突出", "bullet": True, "size": 13},
    ] + ([{"t": f"DiffBird（style）：{A['diff_style']['worst']*100:.1f}（B：{B['diff_style']['worst']*100:.1f}）",
           "bullet": True, "size": 13}] if 'diff_style' in A else []) + \
        ([{"t": f"DiffBird（style，150/组）：{A['diff_style150']['worst']*100:.1f}（B：{B['diff_style150']['worst']*100:.1f}）",
           "bullet": True, "size": 13}] if 'diff_style150' in A else []) + [
        {"t": "两套协议一起报告，避免把选模准则差异误当成方法差异。", "size": 13,
         "color": GREY, "after": 0},
    ], spacing=1.15)
    if (FIG / "fig_protocol.png").exists():
        pass
    add_notes(s, "A 协议完全不用组标签，但绝对最差组更低。我们把它作为敏感性分析，"
                 "不是拿它替代主结果。")

# ================= slide 13: conclusion & limitations =================
s = prs.slides.add_slide(BLANK)
add_title(s, "结论与局限", "结论", 13)
add_text(s, 0.55, 1.25, 6.2, 5.5, [
    {"t": "结论", "size": 17, "bold": True, "color": DARK, "after": 3},
    {"t": "DiffBird（style）：worst 73.02 vs ERM 70.04（+3.0）", "bullet": True, "size": 15},
    {"t": "优于等量 Dup（+2.6）与 RandAug（+2.4）", "bullet": True, "size": 15},
    {"t": "WrongLabel 63.29：语义对应是关键", "bullet": True, "size": 15},
    {"t": "DRO 修正：70.35 → 80.06；仍低于 GroupDRO 83.83", "bullet": True, "size": 15},
    {"t": "扩散模型做数据增强有效，但依赖 prompt 领域对齐", "bullet": True, "size": 15,
     "bold": True, "color": DARK},
], spacing=1.2)
add_text(s, 6.9, 1.25, 6.0, 5.5, [
    {"t": "局限", "size": 17, "bold": True, "color": DARK, "after": 3},
    {"t": "单数据集 / 单骨干 / 单生成模型；3 个种子", "bullet": True, "size": 15},
    {"t": "最差组测试集只有 642 张，效应置信区间较宽", "bullet": True, "size": 15},
    {"t": "主协议 B 的选模用了验证组标签", "bullet": True, "size": 15},
    {"t": "WrongLabel / DRO-fix 用 base 合成集", "bullet": True, "size": 15},
    {"t": "尚无背景翻转测试 / Grad-CAM 等机制证据", "bullet": True, "size": 15},
    {"t": "未来：CLIP 过滤、LoRA 域适配、多数据集、更强骨干", "size": 13,
     "color": GREY, "bullet": True},
], spacing=1.2)
add_notes(s, "结论：在标准基线上，style DiffBird 最差组 +3.0 且优于 Dup/RandAug；DRO 修正后 80.06；"
             "仍低于 GroupDRO。局限要主动说：单数据集、3 seeds、G2 642 张、协议 B 用 val 组标签。")

# ================= slide 14: reproducibility =================
s = prs.slides.add_slide(BLANK)
add_title(s, "复现与项目结构", "代码、配置与结果全部可复算", 14)
tree = [
    "DiffBird/",
    "├── configs/s3.yaml            # 生成与训练配置",
    "├── src/u10/                   # data / train / gen / studies",
    "├── scripts/",
    "│   ├── generate.py            # 生成 base / style 合成集",
    "│   ├── run_v5_matrix.sh       # 主矩阵（B 协议）",
    "│   ├── run_v5A_matrix.sh      # 协议 A",
    "│   ├── report.sh/.py          # 表、图、FINAL_REPORT.md",
    "│   └── sig.py                 # 配对 McNemar",
    "├── outputs/s3_v5/            # 结果（runs / preds / figs）",
    "├── final/                     # 本报告与 PPT",
    "└── README.md",
]
add_text(s, 0.55, 1.15, 6.6, 5.5, [{"t": ln, "size": 11.5, "color": TEXT, "after": 0}
                                  for ln in tree], spacing=1.0)
add_text(s, 7.5, 1.2, 5.3, 5.3, [
    {"t": "复现命令", "size": 15, "bold": True, "color": DARK, "after": 4},
    {"t": "bash scripts/prepare_data.sh", "size": 11.5},
    {"t": "bash scripts/download_models.sh", "size": 11.5},
    {"t": "python scripts/generate.py \\", "size": 11.5, "after": 0},
    {"t": "  --prompt-set style --per-combo 300 \\", "size": 11.5, "after": 0},
    {"t": "  --out outputs/gen_style300 --gpu 3", "size": 11.5, "after": 4},
    {"t": "bash scripts/run_v5_matrix.sh", "size": 11.5},
    {"t": "bash scripts/report.sh --root outputs/s3_v5", "size": 11.5},
    {"t": "python scripts/sig.py --root outputs/s3_v5 \\", "size": 11.5, "after": 0},
    {"t": "  --pair diff_style:erm --pair diff_style:dup", "size": 11.5, "after": 12},
    {"t": "GitHub: github.com/NaiChenXing/DiffBird", "size": 13, "bold": True, "color": BLUE},
    {"t": "报告与 PPT：final/ 目录", "size": 13, "color": TEXT, "after": 0},
], spacing=1.1)
add_notes(s, "代码结构与复现命令。所有结果都在 outputs/s3_v5，报告和 PPT 在 final/。")

# ================= slide 15: Q&A =================
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = DARK; bg.line.fill.background()
add_text(s, 0.9, 2.5, 11.6, 1.0, [{"t": "谢谢！欢迎提问", "size": 44, "bold": True,
                                    "color": WHITE}], align=PP_ALIGN.CENTER)
add_text(s, 0.9, 3.75, 11.6, 0.6, [{"t": "DiffBird — Diffusion-generated counterfactual birds", "size": 18,
                                    "color": RGBColor(0xBF, 0xD3, 0xEA)}], align=PP_ALIGN.CENTER)
add_text(s, 0.9, 5.7, 11.6, 0.6, [{"t": "代码、结果与复现：DiffBird 仓库 ｜ 报告与 PPT：final/",
                                   "size": 14, "color": RGBColor(0xD9, 0xE8, 0xF7)}],
         align=PP_ALIGN.CENTER)
add_notes(s, "Q&A。可提前准备的问题：为什么 v3 的 +5.5 不算？为什么不用 GroupDRO 作为方法？"
             "WrongLabel 为什么用 base 集？A 协议结果如何解释？")

prs.save(FINAL / "DiffBird_v5_汇报.pptx")
print("saved slides,", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
