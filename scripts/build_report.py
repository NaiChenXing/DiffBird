#!/usr/bin/env python
"""Build the final v5 course report (DOCX) from the saved run records."""
import json, math, shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "final"
FIG = FINAL / "figures"
FINAL.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def load(d):
    runs = defaultdict(list)
    for p in sorted((ROOT / "outputs" / d / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[r["run"]].append(r)
    return runs


def st(rows):
    w = [x["worst_group"] for x in rows]
    a = [x["acc"] for x in rows]
    return dict(n=len(rows), acc=float(np.mean(a)), acc_sd=float(np.std(a)),
                worst=float(np.mean(w)), worst_sd=float(np.std(w)),
                groups=[float(np.mean([x["groups"][str(i)] for x in rows])) for i in range(4)],
                worst_seeds=[x["worst_group"] for x in rows])


B = load("s3_v5")
_A = load("s3_v5A") if (ROOT / "outputs/s3_v5A/runs").exists() else {}
A_KEYS = ("erm", "diff", "dup", "randaug", "wronglabel", "diff_style", "diff_style150")
A = _A if all(k in _A and len(_A[k]) == 3 for k in A_KEYS) else {}
SB = {k: st(v) for k, v in B.items()}
SA = {k: st(v) for k, v in A.items()}

LABELS = {
    "erm": "ERM", "diff": "Diff（base prompt）", "diff_style": "DiffBird（style）",
    "diff_style150": "DiffBird（style，150/组）", "dup": "Dup 对照",
    "randaug": "RandAug 对照", "wronglabel": "WrongLabel 对照",
    "groupdro": "GroupDRO（组标签）", "diff_dro_fix": "DiffBird+DRO-fix",
}
ORDER = ["erm", "diff", "diff_style", "diff_style150", "dup", "randaug",
         "wronglabel", "groupdro", "diff_dro_fix"]
A_ORDER = ["erm", "diff", "diff_style", "diff_style150", "dup", "randaug", "wronglabel"]


def binom_p(k, n):
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar_g2(path_a, path_b):
    a = np.load(path_a)
    b = np.load(path_b)
    sel = a["group"] == 2
    ya = a["pred"][sel] == a["y"][sel]
    yb = b["pred"][sel] == b["y"][sel]
    n10 = int(np.sum(ya & ~yb))
    n01 = int(np.sum(~ya & yb))
    return n10, n01, binom_p(n10, n10 + n01)


def pfmt(p):
    if p >= 0.001:
        return f"{p:.3f}"
    return f"{p:.1e}"


# ---------- figures ----------
for name in ("fig_compare.png", "fig_groups.png"):
    src = ROOT / "outputs/s3_v5" / name
    if src.exists():
        shutil.copy(src, FIG / name)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _c in ("Noto Sans CJK SC", "Noto Serif CJK SC", "WenQuanYi Zen Hei", "AR PL UMing TW MBE"):
    if _c in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [_c]
        break
plt.rcParams["axes.unicode_minus"] = False

if A:
    common = [k for k in A_ORDER if k in SB and k in SA]
    if common:
        xs = np.arange(len(common))
        w = 0.38
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.bar(xs - w / 2, [SB[k]["worst"] * 100 for k in common], w,
               label="B：val_worst_group 选模", color="#1f4e79")
        ax.bar(xs + w / 2, [SA[k]["worst"] * 100 for k in common], w,
               label="A：val_acc 选模（全程不用组标签）", color="#e67e22")
        ax.set_xticks(xs, [LABELS.get(k, k) for k in common], fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("worst-group (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("选模协议对最差组精度的影响（3 种子均值）")
        fig.tight_layout()
        fig.savefig(FIG / "fig_protocol.png", dpi=150)
        plt.close(fig)


# ---------- docx helpers ----------
def set_style_font(style, name, size=None, bold=None, color=None):
    style.font.name = name
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), name)


def add_page_number(section):
    from docx.oxml import OxmlElement
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)


def para(doc, text, size=10.5, bold=False, indent=True, align=None, space_after=4,
         color=None, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    return p


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.3
    r = p.add_run(text)
    r.font.size = Pt(size)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    return p


def add_table(doc, headers, rows, font=9, widths=None, align_left_first=True):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(font)
    # repeat the header row and prevent rows from splitting across pages
    trPr = t.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
    for row in t.rows:
        _trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); _trPr.append(cs)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_left_first)
                           else WD_ALIGN_PARAGRAPH.CENTER)
            r = p.add_run(str(v))
            r.font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return t


def add_figure(doc, path, width_cm=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    return p


# ---------- document ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for m in ("top_margin", "bottom_margin"):
    setattr(sec, m, Cm(2.3))
sec.left_margin = sec.right_margin = Cm(2.4)
add_page_number(sec)

set_style_font(doc.styles["Normal"], "宋体", size=10.5)
set_style_font(doc.styles["Heading 1"], "黑体", size=15, bold=True,
               color=RGBColor(0x1F, 0x3A, 0x5F))
set_style_font(doc.styles["Heading 2"], "黑体", size=12.5, bold=True,
               color=RGBColor(0x1F, 0x3A, 0x5F))
set_style_font(doc.styles["Heading 3"], "黑体", size=11.5, bold=True,
               color=RGBColor(0x1F, 0x3A, 0x5F))

# ---- cover ----
for _ in range(5):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("课程大作业 · 第十单元（扩散模型）应用研究"); r.font.size = Pt(13); r.bold = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("DiffBird"); r.font.size = Pt(34); r.bold = True; r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("基于扩散模型的反事实数据增强"); r.font.size = Pt(20); r.bold = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("—— 利用 Stable Diffusion 生成反事实样本，缓解 Waterbirds 背景虚假相关")
r.font.size = Pt(12.5)
doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("最终版 v5  ·  2026 年 12 月"); r.font.size = Pt(12)
doc.add_paragraph(); doc.add_paragraph()
add_table(doc, ["项目", "内容"], [
    ["课程", "深度学习 / 扩散模型（第十单元）"],
    ["作业要求", "基于 Diffusion Model 的应用研究：以预训练模型对公开分类数据集做数据增强，检验有效性"],
    ["方法", "DiffBird：Stable Diffusion v1.5 文生图生成反事实组合 + ResNet-50 训练"],
    ["数据集", "Waterbirds（CUB-200 鸟类 × Places 背景）"],
    ["代码与结果", "DiffBird 仓库；outputs/s3_v5（本报告主结果）"],
    ["小组", "＿＿＿＿＿＿＿＿（成员与分工见提交表）"],
], font=10, widths=[3.0, 12.0])
doc.add_page_break()

# ---- abstract ----
doc.add_heading("摘要", level=1)
para(doc, "在存在类别—背景强相关的数据集中，深度分类器常把背景当作“捷径”，导致平均精度看似很高、"
          "少数群体却大幅崩溃。本报告以 Waterbirds 为基准，提出并系统评估 DiffBird：使用预训练 "
          "Stable Diffusion v1.5 文生图模型直接生成训练集中稀有的反事实组合（水鸟站在陆地、陆鸟站在水面），"
          "混入 ResNet-50 的训练。最终版 v5 将 prompt 对齐到数据集真实分布（CUB 物种名，以及低分辨率、"
          "杂乱背景等风格词），并设计了三类归因对照——等量真实复制（Dup）、等量 RandAugment、"
          "同图翻转标签（WrongLabel）——以及组标签上界 GroupDRO。全部实验以 3 个随机种子重复，"
          "采用 ImageNet 标准归一化；主协议 B 以验证集最差组精度选模。")
para(doc, f"结果显示：DiffBird（style）的最差组精度为 {SB['diff_style']['worst']*100:.2f}%"
          f"±{SB['diff_style']['worst_sd']*100:.2f}，较 ERM（{SB['erm']['worst']*100:.2f}%"
          f"±{SB['erm']['worst_sd']*100:.2f}）提升 {(SB['diff_style']['worst']-SB['erm']['worst'])*100:.1f} pt，"
          f"并优于 Dup（{SB['dup']['worst']*100:.2f}%）与 RandAug（{SB['randaug']['worst']*100:.2f}%）；"
          f"平均精度 {SB['diff_style']['acc']*100:.2f}% 也高于 ERM 的 {SB['erm']['acc']*100:.2f}%。"
          f"WrongLabel 对照降至 {SB['wronglabel']['worst']*100:.2f}%，支持增益来自生成内容与标签的正确对应，"
          "而非样本量或普通增强。DiffBird 仍未达到使用训练组标签的 GroupDRO"
          f"（{SB['groupdro']['worst']*100:.2f}%）；在把 DRO 组权重的更新限制为仅真实样本后，"
          f"DiffBird+DRO-fix 达到 {SB['diff_dro_fix']['worst']*100:.2f}%，明显优于此前未修正的混合方案（70.35%）。"
          "报告同时给出纯用 val_acc 选模的协议 A 敏感性分析、完整项目结构与复现方式。")
para(doc, "关键词：扩散模型；数据增强；反事实样本；虚假相关；Waterbirds；Stable Diffusion；GroupDRO",
     indent=False)

# ---- 1 ----
doc.add_heading("1 引言", level=1)
doc.add_heading("1.1 作业背景与选题", level=2)
para(doc, "第十单元课程大作业要求“基于 Diffusion Model 的应用研究”，并指出可以利用预训练扩散模型对公开图像"
          "分类数据集进行数据增强，研究其对分类任务的有效性。我们选择 Waterbirds 这一经典的虚假相关"
          "（spurious correlation）基准：分类标签是鸟类类型，但训练数据中鸟类类型与背景高度共现，"
          "因此模型很容易把“水/陆地”当成判别依据，在少数组合上表现崩溃。")
para(doc, "我们的出发点是：扩散模型的强项是“按文本生成任意组合的图像”。如果让它直接生成训练集中稀有的"
          "反事实组合（水鸟@陆地、陆鸟@水面），就能在不做分割/检测/图像对齐的情况下补充少数群体样本。"
          "问题在于这类生成样本是否真的有用、增益是否来自“扩散生成的反事实内容”本身——这正是本报告要回答的。")

doc.add_heading("1.2 数据集与问题定义", level=2)
para(doc, "Waterbirds 由 CUB-200 鸟类图像与 Places 背景合成。任务为二分类：陆鸟（y=0）与水鸟（y=1）；"
          "每张图像另有背景属性（陆地 place=0、水面 place=1），由此定义四个组 group = 2y + place。"
          "表 1 给出各划分的样本数。")
add_table(doc, ["划分", "陆鸟/陆地（G0）", "陆鸟/水面（G1）", "水鸟/陆地（G2）", "水鸟/水面（G3）", "总计"], [
    ["训练集", "3,498", "184", "56", "1,057", "4,795"],
    ["验证集", "467", "466", "133", "133", "1,199"],
    ["测试集", "2,255", "2,255", "642", "642", "5,794"],
], font=9)
caption(doc, "表 1  Waterbirds 各划分的组样本数")
para(doc, "训练集中“水鸟/陆地”（G2）只有 56 张，“陆鸟/水面”（G1）只有 184 张，与多数组合相差 1–2 个数量级。"
          "因此 ERM 的平均精度可以做到 86% 以上，但 G2 只有约 70%。我们以最差组精度（worst-group）"
          "作为主要的去偏指标，同时报告平均精度和四个组的精度。")

doc.add_heading("1.3 主要工作与贡献", level=2)
bullet(doc, "提出 DiffBird：用预训练 Stable Diffusion v1.5 文生图直接生成两种反事实组合，"
            "流程不依赖分割、检测或图像对齐。")
bullet(doc, "发现并验证了 prompt 与数据分布的“领域对齐”是关键：通用 base prompt 几乎无增益（69.26%），"
            "而加入物种名、低分辨率、杂乱背景等风格词后，最差组提升到 73.02%。")
bullet(doc, "设计三类归因对照（Dup、RandAugment、WrongLabel）与组标签上界 GroupDRO，配合 3 个种子、"
            "配对 McNemar 检验，把“数据量/普通增强/任意合成图”的替代解释逐一排除。")
bullet(doc, "指出并修正 GroupDRO 与合成数据的负向交互：组权重若被易拟合的合成样本稀释，最差组会下降；"
            "改为只用真实样本更新组权重后，DiffBird+DRO 从 70.35% 提升到 80.06%。")
bullet(doc, "给出选模协议敏感性分析（B：val_worst_group；A：val_acc、全程不用组标签），并完整说明"
            "代码结构、配置、结果文件与复现命令。")

doc.add_heading("1.4 版本演进", level=2)
para(doc, "项目经历了从“局部重绘”到“文生图直接生成”、再到“领域对齐 prompt + 严格对照”的迭代。"
          "表 2 概括各版本，其中 v1/v3 与 v4/v5 的评测协议不同，数字不能直接跨版本比较。")
add_table(doc, ["版本", "关键做法", "ERM worst", "Diff worst", "说明"], [
    ["v1", "SAM 分割 + SD inpainting 重绘背景", "61.21", "67.29", "质控阈值误杀 90% 样本，样本质量差"],
    ["v2", "放宽质控阈值并重过滤（4,212 张）", "—", "—", "未单独训练；随后改用文生图路线"],
    ["v3", "文生图（base prompt），2 种子，val_acc 选模", "61.21", "66.67", "0.5 归一化与预训练权重不匹配"],
    ["v4", "ImageNet 归一化 + val_worst_group 选模 + 3 种子", "70.04", "69.16", "校准后基线追上，原增益消失"],
    ["v5", "v4 校准 + style prompt + 归因对照 + DRO 修正", "70.04", "73.02", "本报告正式版"],
], font=8.5)
caption(doc, "表 2  版本演进与最差组精度（%）")
para(doc, "这段演进本身也是一个结论：v3 的 +5.5 pt 主要来自一个被削弱的基线（非标准归一化 + 按平均精度选模）；"
          "在 v4 校准后，同样的方法不再有增益；v5 通过领域对齐的 prompt 才重新获得稳定、可归因的提升。")

# ---- 2 ----
doc.add_heading("2 相关工作", level=1)
para(doc, "组鲁棒性（group robustness）。Sagawa 等人提出 GroupDRO，将目标写成组风险的分布鲁棒优化，"
          "在训练时用组标签自适应地提高高损失组的权重；JTT（Liu 等）则两阶段地放大第一阶段错分样本的权重，"
          "不需要训练期组标签。Waterbirds 是这些工作的标准评测集之一。我们的 GroupDRO 对照属于“使用组标签”"
          "的上界，DiffBird 与 Dup/RandAug/WrongLabel 则在训练时不使用组标签。")
para(doc, "数据增强与扩散模型。RandAugment 等经典增强通过几何/颜色变换扩充数据；近年的工作则用生成模型"
          "合成样本。Stable Diffusion（Rombach 等）把扩散过程放到潜空间，支持高质量文生图。与直接使用"
          "生成图像不同，我们的重点是生成“与标签语义对应的反事实组合”，并用对照实验检验其是否提供了"
          "超出数据量本身的增益。")
para(doc, "与我们的关系。本报告不提出新的扩散模型结构，而是把扩散模型用作反事实数据生成器，并回答"
          "“生成的数据是否真的有用、为什么有用”这两个问题；这也是课程作业“研究其有效性”的要求。")

# ---- 3 ----
doc.add_heading("3 方法", level=1)
doc.add_heading("3.1 总体流程", level=2)
para(doc, "DiffBird 的流程分为四步：（1）选定训练集中稀有的两个组合；（2）用预训练扩散模型按组合生成"
          "反事实样本；（3）把合成样本与真实训练集混合，训练下游分类器；（4）在四个组上评估平均精度和最差组精度。"
          "生成阶段不需要任何真实图像作为条件，也不需要分割/检测/对齐。")
para(doc, "训练数据构成为 4,795 张真实图像 + 600 张合成图像（两种组合各 300 张，占训练集约 12.5%）。"
          "对照与消融只改变“额外样本的来源/数量”，其余设置（网络、超参、种子、选模协议）完全一致。")

doc.add_heading("3.2 反事实样本生成", level=2)
para(doc, "生成模型为预训练的 stable-diffusion-v1-5/stable-diffusion-v1-5（fp16），采样 25 步、"
          "classifier-free guidance 7.5，先生成 512×512，再以双三次插值缩放到 224×224 供分类器使用。"
          "两个组合的 prompt 均由“物种/类别 + 姿态 + 背景 + 风格”组成，并使用互斥的负向词抑制背景泄漏。"
          "表 3 给出最终版（style）的要点；v3/v4 的 base prompt 仅使用通用的 waterbird/landbird。")
add_table(doc, ["目标组合", "正向 prompt 要点", "负向词要点"], [
    ["水鸟 @ 陆地（G2）", "duck/gull/heron/goose/coot/moorhen + on grass / dry land / meadow + "
                        "low resolution, natural wildlife photograph, cluttered background", "water, lake, river, pond, ocean, sea, stream, "
                        "reflection, swimming, wet；studio, clean background, bokeh, illustration"],
    ["陆鸟 @ 水面（G1）", "sparrow/finch/warbler/cardinal/jay/oriole + in shallow water / puddle / wetland + "
                        "low resolution, natural wildlife photograph, cluttered background", "grass, lawn, meadow, dry land, soil, dirt, "
                        "tree branch, forest；studio, clean background, bokeh, illustration"],
], font=8.5, widths=[2.6, 7.6, 6.0])
caption(doc, "表 3  style prompt 配置（每个组合 6 条物种 prompt 轮换采样）")
para(doc, "图 1 对比了 base 与 style prompt 的生成样本。base 样本更“干净、通用”，背景常出现水面泄漏；"
          "style 样本则更接近 Waterbirds 的 CUB 鸟类外观与杂乱背景。")
add_figure(doc, FIG / "fig_samples.png", 13.5)
caption(doc, "图 1  base prompt（上两行）与 style prompt（下两行）的生成样本对比")

doc.add_heading("3.3 训练设置与对照设计", level=2)
para(doc, "下游分类器统一使用 ImageNet-1K 预训练 ResNet-50，输入 224×224，训练 30 个 epoch，"
          "batch size 64，SGD（学习率 1e-3、momentum 0.9、Nesterov、weight decay 5e-4），5% 预热余弦退火，"
          "混合精度训练，3 个随机种子（0/1/2）。所有方法的分类器结构、训练轮数与超参数一致。")
add_table(doc, ["名称", "额外数据", "目的 / 说明"], [
    ["ERM", "无", "标准基线（平均损失训练）"],
    ["Diff（base prompt）", "600 张 base prompt 合成图", "Prompt 消融对照（v3/v4 使用的通用 prompt）"],
    ["DiffBird（style）", "600 张 style prompt 合成图", "本报告主方法"],
    ["DiffBird（style，150/组）", "300 张 style 合成图", "合成比例消融"],
    ["Dup 对照", "600 张真实图复制（随机抽样）", "排除“只是多了样本”的解释"],
    ["RandAug 对照", "600 张真实图做 RandAugment", "排除“普通增强同样有效”的解释"],
    ["WrongLabel 对照", "600 张 base 合成图，标签翻转", "排除“任意合成图都行”；检验标签—内容对应"],
    ["GroupDRO", "无", "使用训练组标签的上界基线（η=0.01）"],
    ["DiffBird+DRO-fix", "600 张 base 合成图（组权重修正）", "检验 GroupDRO 与合成数据的交互"],
], font=8.5, widths=[4.2, 6.2, 5.8])
caption(doc, "表 4  实验矩阵（B 协议：ImageNet 归一化 + val_worst_group 选模）")
para(doc, "关于对照的分工：Dup 控制“样本数量”，RandAug 控制“普通增强”，WrongLabel 用同一批图像但翻转标签，"
          "用于检验“内容与标签的对应关系”是否重要；三者与 DiffBird 的唯一差别就是额外样本的内容/标签。"
          "需要说明的是，WrongLabel 与 DiffBird+DRO-fix 使用的是 base prompt 的合成集，而不是 style 合成集；"
          "因此它们的对照关系比 style 主方法本身弱一些，这一点在讨论中会如实说明。")

doc.add_heading("3.4 GroupDRO 与组权重稀释修正", level=2)
para(doc, "GroupDRO 为每个组维护一个权重 q_g，按组损失更新 q_g ∝ q_g·exp(η·L_g)，再最小化 Σ q_g L_g。"
          "当把合成样本直接混入训练时，合成样本通常比真实少数样本更容易拟合，会拉低该组的平均损失，"
          "使 q_g 误判“这组已经学好”而下调权重——即组权重被合成样本稀释。v4 中 Diff+DRO 仅有 70.35%，"
          "就是这一现象的直接后果。")
para(doc, "v5 的修正（DiffBird+DRO-fix）是：合成样本仍参与前向与梯度，但组权重 q 的更新只使用真实样本的组损失"
          "（实现上把合成样本的组编号偏移到 4–7，更新时只取 0–3 的损失）。这样既利用了合成样本的梯度，"
          "又不会让它们污染组统计。")

doc.add_heading("3.5 评价指标、选模协议与统计检验", level=2)
para(doc, "评价指标：平均精度（全部测试样本）、最差组精度（四个组精度的最小值）、四个组各自的精度。"
          "所有结果报告 3 个种子的均值 ± 标准差。")
para(doc, "选模协议 B（主结果）：用验证集最差组精度选择最优 epoch（平局时用平均精度）。这与主指标一致，"
          "也是组鲁棒性文献中的常见做法；它使用了验证集的组标签，但训练阶段不使用组标签。"
          "选模协议 A（敏感性分析）：只按验证集平均精度选模，训练与选模都不看组标签。两者用同一套代码，"
          "仅切换 select_by。")
para(doc, "显著性检验：保存每个 run 的测试集预测，使用配对 McNemar 检验。由于我们更关心少数群体，"
          "除整体测试集外，还单独在 G2（642 张）上做配对检验；并对三个种子分别报告 p 值，"
          "避免把同一种子下的测试集重复计入的“合并 p 值”当作独立证据。")

# ---- 4 ----
doc.add_heading("4 实验设置", level=1)
para(doc, "硬件：NVIDIA RTX 4090（24 GB）。软件：Python 3.13、PyTorch 2.6（cu124）、torchvision 0.21、"
          "diffusers、transformers。数据与合成集：真实训练集 4,795 张；style 合成集 600 张（300/组合）；"
          "base 合成集 600 张（用于 base 消融与对照）；style 轻量集 300 张（150/组合）。")
para(doc, "所有训练 run 的结果（每个种子一个 JSON）保存在 outputs/s3_v5/runs/，汇总在 outputs/s3_v5/summary.json；"
          "测试集预测保存在 outputs/s3_v5/preds/。脚本 scripts/report.py 生成汇总表与图，scripts/sig.py 做检验。"
          "本报告中的每个数字都可以由这些文件复算。")

# ---- 5 ----
doc.add_heading("5 结果", level=1)
doc.add_heading("5.1 主结果（B 协议）", level=2)
rows = []
for k in ORDER:
    if k not in SB:
        continue
    s = SB[k]
    rows.append([LABELS[k], f"{s['acc']*100:.2f} ± {s['acc_sd']*100:.2f}",
                 f"{s['worst']*100:.2f} ± {s['worst_sd']*100:.2f}",
                 "是" if k in ("groupdro", "diff_dro_fix") else "否"])
add_table(doc, ["方法", "平均精度（%）", "worst-group（%）", "训练用组标签"], rows,
          font=9, widths=[6.2, 3.6, 4.0, 2.6])
caption(doc, "表 5  v5 主结果（B 协议，3 种子均值 ± 标准差）")
para(doc, f"主方法 DiffBird（style）的平均精度为 {SB['diff_style']['acc']*100:.2f}%，最差组为 "
          f"{SB['diff_style']['worst']*100:.2f}%。与 ERM 相比，最差组提升 "
          f"{(SB['diff_style']['worst']-SB['erm']['worst'])*100:.1f} pt；与 Dup、RandAug 相比分别提升 "
          f"{(SB['diff_style']['worst']-SB['dup']['worst'])*100:.1f} pt 和 "
          f"{(SB['diff_style']['worst']-SB['randaug']['worst'])*100:.1f} pt。"
          f"作为上界的 GroupDRO 达到 {SB['groupdro']['worst']*100:.2f}%，说明组标签仍然是最强的去偏信号；"
          f"DiffBird+DRO-fix 达到 {SB['diff_dro_fix']['worst']*100:.2f}%。")
add_figure(doc, FIG / "fig_compare.png", 16.0)
caption(doc, "图 2  v5 各方法在平均精度（左）和最差组精度（右）上的对比；黑点为 3 个种子的各自结果")
add_figure(doc, FIG / "fig_groups.png", 14.5)
caption(doc, "图 3  各方法在四个组上的测试精度热图")

doc.add_heading("5.2 逐种子表现与显著性", level=2)
para(doc, "DiffBird（style）的三个种子最差组分别为 "
          + "、".join(f"{w*100:.2f}%" for w in sorted(SB["diff_style"]["worst_seeds"])) +
          "，均高于 ERM、Dup、RandAug 的对应种子；说明提升不是由某个“幸运种子”造成的。表 6 给出 G2 上的"
          "逐种子配对 McNemar p 值。")
rows = []
for other in ("erm", "dup", "randaug", "wronglabel"):
    ps = []
    for s in range(3):
        pa = ROOT / f"outputs/s3_v5/preds/diff_style_s{s}.npz"
        pb = ROOT / f"outputs/s3_v5/preds/{other}_s{s}.npz"
        if pa.exists() and pb.exists():
            _, _, p = mcnemar_g2(pa, pb)
            ps.append(pfmt(p))
        else:
            ps.append("—")
    rows.append([LABELS[other]] + ps)
add_table(doc, ["对照", "seed 0", "seed 1", "seed 2"], rows, font=9)
caption(doc, "表 6  G2（水鸟/陆地，642 张）上的配对 McNemar p 值：DiffBird（style）vs 各对照")
para(doc, "对 RandAug，三个种子均显著（p < 0.01）；对 ERM 与 Dup，两个种子极显著（p < 1e-4），"
          "第三个种子为边缘显著（p ≈ 0.08–0.09）；对 WrongLabel 三个种子都极显著。"
          "需要注意，G2 只有 642 张，单组效应量的可检测性有限；我们没有把三个种子的同一测试集"
          "简单合并成一个 p 值来夸大证据强度。")

doc.add_heading("5.3 分组分析", level=2)
para(doc, f"DiffBird（style）相对 ERM 的增益集中在 G2：{SB['diff_style']['groups'][2]*100:.1f}% vs "
          f"{SB['erm']['groups'][2]*100:.1f}%（+{(SB['diff_style']['groups'][2]-SB['erm']['groups'][2])*100:.1f} pt）；"
          f"G1 也有小幅提升（{SB['diff_style']['groups'][1]*100:.1f}% vs {SB['erm']['groups'][1]*100:.1f}%）；"
          "多数组合 G0/G3 基本不变（都在 95% 以上）。这与“补充的是少数组合的反事实样本”的预期一致。"
          "GroupDRO 则通过组权重把四个组拉得更平（G1 90.4%、G2 84.9%），代价是 G3 有所下降，"
          "这也是它平均精度低于其最差组优势的原因。")

doc.add_heading("5.4 消融：prompt 与合成比例", level=2)
bullet(doc, f"Prompt：base prompt 的 Diff 最差组 {SB['diff']['worst']*100:.2f}%，换用 style prompt 后为 "
            f"{SB['diff_style']['worst']*100:.2f}%，提升 {(SB['diff_style']['worst']-SB['diff']['worst'])*100:.1f} pt。"
            "这是 v5 中单项贡献最大的改动。")
bullet(doc, f"合成比例：style 600 张（300/组）为 {SB['diff_style']['worst']*100:.2f}%，style 300 张（150/组）为 "
            f"{SB['diff_style150']['worst']*100:.2f}%；差异（{(SB['diff_style']['worst']-SB['diff_style150']['worst'])*100:.1f} pt）"
            "小于种子标准差，不能认为 300/组 更差；两者都明显优于 ERM。")
bullet(doc, f"平均精度与最差组的取舍：base prompt 的平均精度更高（{SB['diff']['acc']*100:.2f}%）而最差组更低（"
            f"{SB['diff']['worst']*100:.2f}%），style prompt 的平均精度略低（{SB['diff_style']['acc']*100:.2f}%）"
            f"而最差组更高；DiffBird（style）是“更去偏”的一组配置。")

doc.add_heading("5.5 归因对照：增益来自哪里", level=2)
para(doc, f"表 5 中，Dup（{SB['dup']['worst']*100:.2f}%）与 RandAug（{SB['randaug']['worst']*100:.2f}%）"
          f"只比 ERM（{SB['erm']['worst']*100:.2f}%）高不到 1 pt，而 DiffBird（style）为 "
          f"{SB['diff_style']['worst']*100:.2f}%。如果增益只是“多了 600 张图”，Dup 应该有相同表现；"
          "如果只是“做了增强”，RandAug 也应该有相同表现。两者都没有，因此增益更可能来自合成样本的内容与标签对应。")
para(doc, f"WrongLabel 把同样 600 张合成图的标签翻转，最差组降到 {SB['wronglabel']['worst']*100:.2f}%，"
          "远低于 ERM；这说明“有图像”并不够，标签与内容的正确配对是关键。"
          "不过该对照用的是 base prompt 合成图；我们尚未运行 style 合成图的翻转对照，这是一个可以补强的点。")

doc.add_heading("5.6 GroupDRO 稀释修正", level=2)
para(doc, f"纯 GroupDRO 的最差组为 {SB['groupdro']['worst']*100:.2f}%，使用训练组标签，"
          f"作为上界明显高于所有不用组标签的方法。v4 中把合成样本直接混入 GroupDRO（Diff+DRO）时，"
          f"最差组只有 70.35%；v5 的 DiffBird+DRO-fix 改为“组权重只用真实样本更新”，达到 "
          f"{SB['diff_dro_fix']['worst']*100:.2f}%（+{(SB['diff_dro_fix']['worst']-0.7035)*100:.1f} pt），"
          f"但仍低于纯 GroupDRO（{SB['groupdro']['worst']*100:.2f}%）。"
          "这支持了“合成样本稀释组权重”的机制解释，也说明合成样本目前还不足以替代真正的组标签。")

doc.add_heading("5.7 选模协议敏感性（A 协议）", level=2)
if A:
    para(doc, "A 协议把验证选模改成 val_acc，训练与选模都不看组标签；其余与 B 完全一致。表 7 与图 4 给出结果。")
    rows = []
    for k in A_ORDER:
        if k in SA:
            s = SA[k]
            rows.append([LABELS[k], f"{s['acc']*100:.2f} ± {s['acc_sd']*100:.2f}",
                         f"{s['worst']*100:.2f} ± {s['worst_sd']*100:.2f}"])
    add_table(doc, ["方法", "平均精度（%）", "worst-group（%）"], rows, font=9)
    caption(doc, "表 7  A 协议（val_acc 选模，不使用组标签）结果")
    add_figure(doc, FIG / "fig_protocol.png", 15.0)
    caption(doc, "图 4  B 与 A 两种选模协议下的最差组精度对比")
    para(doc, f"在 A 协议下，所有方法的绝对最差组都低于 B（因为不再用最差组挑 epoch）。"
              f"DiffBird（style）为 {SA['diff_style']['worst']*100:.2f}%，"
              f"DiffBird（style，150/组）为 {SA['diff_style150']['worst']*100:.2f}%，"
              f"均高于 ERM（{SA['erm']['worst']*100:.2f}%）、Dup（{SA['dup']['worst']*100:.2f}%）"
              f"与 RandAug（{SA['randaug']['worst']*100:.2f}%）。"
              "这说明在不使用组标签的评测协议下，style 变体仍有优势；但两套协议的绝对数值不可直接比较，"
              "同时报告是为了避免把选模准则的差异误当成方法差异。")
else:
    para(doc, "A 协议（val_acc 选模）在最终整理时仍在运行，结果尚未纳入本报告。")

# ---- 6 ----
doc.add_heading("6 讨论", level=1)
doc.add_heading("6.1 为什么 style prompt 有效", level=2)
para(doc, "Waterbirds 的类别虽然只有“水鸟/陆鸟”，视觉上却对应 CUB-200 的具体物种。通用 prompt"
          "（“a waterbird…”）容易生成鸭子、海鸥等少数几种、且画面干净的标准照，与 CUB 鸟类、"
          "低分辨率、杂乱背景的真实分布差距较大；分类器难以把“合成域”的特征迁移到真实少数样本上。"
          "style prompt 同时做了三件事：覆盖更多物种（duck/gull/heron/…、sparrow/finch/warbler/…）、"
          "加入低分辨率与杂乱背景等风格词、使用互斥负向词抑制背景泄漏。base→style 的 +3.8 pt 提升"
          "以及图 1 的样本差异，都支持“领域对齐”是主要因素的解释。")
doc.add_heading("6.2 为什么仍未超过 GroupDRO", level=2)
para(doc, "GroupDRO 在训练时直接使用组标签并为难组加权，信息量远大于“生成 600 张样本”。"
          "DiffBird 只使用真实数据的 12.5% 合成样本、训练期无组标签，且合成图像仍存在域差距；"
          "因此最差组落后约 10 pt 是合理的。DRO-fix 把差距从 13.5 pt 缩小到 3.8 pt，说明合成样本"
          "在正确的 DRO 记账方式下确实有互补价值。")
doc.add_heading("6.3 统计与实验设计的局限", level=2)
bullet(doc, "只有 Waterbirds 一个数据集、ResNet-50 一个骨干、Stable Diffusion v1.5 一个生成模型；"
            "结论不能直接外推到其他虚假相关数据集或更强的扩散模型。")
bullet(doc, "3 个种子、每种子 1 个模型；最差组测试集只有 642 张，效应量的置信区间较宽。"
            "GroupDRO 之外的多数方法差距在 2–4 pt，虽然配对检验支持，但需要更多种子/数据集确认。")
bullet(doc, "主协议 B 在验证选模时用了组标签；训练阶段没有用。若要求“任何阶段都不用组标签”，"
            "应参考 A 协议。"
            "存在多种 prompt/比例配置，我们报告了全部配置，未按结果删减，但主要方法 style 是事后选出的"
            "最佳变体之一，存在一定选择偏差。")
bullet(doc, "WrongLabel 与 DRO-fix 使用 base 合成集（非 style）；style 合成集的翻转标签对照尚未运行。"
            "此外未做背景翻转测试或 Grad-CAM，因而“模型是否减少背景依赖”的机制证据仍以组精度为主。")
bullet(doc, "合成样本数量、分辨率与 prompt 仍是手工选择；未使用 CLIP 过滤、LoRA 领域微调或 SDXL。")
doc.add_heading("6.4 未来工作", level=2)
para(doc, "（1）用 CLIP 图文一致性、鸟类检测器过滤生成样本，并用 LoRA 在真实训练集上做轻量领域适配；"
          "（2）补充背景翻转测试、背景探针或 Grad-CAM，从机制上验证模型对背景的依赖是否下降；"
          "（3）在更多数据集（如 CelebA、BFFHQ、NICO）与更强骨干（ViT、CLIP）上验证；"
          "（4）研究更大规模合成数据、style+DRO-fix 的联合配置。")

# ---- 7 ----
doc.add_heading("7 结论", level=1)
para(doc, f"我们提出并评估了 DiffBird——用预训练 Stable Diffusion 生成反事实组合来做数据增强。"
          f"在 Waterbirds 上，最终版 DiffBird（style）在 3 个种子上取得 "
          f"{SB['diff_style']['worst']*100:.2f}%±{SB['diff_style']['worst_sd']*100:.2f} 的最差组精度，"
          f"较 ERM（{SB['erm']['worst']*100:.2f}%）提升 {(SB['diff_style']['worst']-SB['erm']['worst'])*100:.1f} pt，"
          f"并优于等量 Dup（{SB['dup']['worst']*100:.2f}%）与 RandAug（{SB['randaug']['worst']*100:.2f}%）对照；"
          f"平均精度也达到 {SB['diff_style']['acc']*100:.2f}%。")
para(doc, "归因方面，WrongLabel 对照的大幅下降与 base prompt 的无效共同说明：不是“任意合成数据”都有效，"
          "而是“与标签语义对应、且分布对齐的反事实生成”在起作用。另一方面，DiffBird 仍低于使用组标签的"
          "GroupDRO；组权重稀释修正可以把 Diff+DRO 从 70.35% 提升到 80.06%，但无法完全替代组标签。"
          "对课程作业而言，这一结果既展示了扩散模型在数据增强上的潜力，也通过对照实验诚实地界定了它的边界。")

# ---- 8 ----
doc.add_heading("8 项目结构与复现", level=1)
para(doc, "最终版（清理后）的项目结构如下（data/ 与 outputs/ 不入 git）：")
mono = [
    "DiffBird/",
    "├── configs/s3.yaml                 # 生成与训练配置",
    "├── src/u10/",
    "│   ├── __init__.py                 # 路径与缓存隔离（HF/TORCH/PIP 缓存）",
    "│   ├── data.py                     # Waterbirds 读取与数组数据集",
    "│   ├── train.py                    # 模型、训练循环、GroupDRO、评估",
    "│   ├── utils.py                    # 配置、seed、日志、设备",
    "│   ├── gen/t2i.py                  # Stable Diffusion 文生图生成器",
    "│   └── studies/s3_spurious.py      # 主实验流程（对照、生成、训练）",
    "├── scripts/",
    "│   ├── env.sh / setup.sh           # 环境变量与依赖安装",
    "│   ├── prepare_data.sh/.py         # 下载并转换 Waterbirds",
    "│   ├── download_models.sh/.py      # 下载 Stable Diffusion v1.5",
    "│   ├── generate.py                 # 生成指定 prompt 组的合成集",
    "│   ├── run_s3.sh                   # 单次实验入口（支持 --set 覆盖）",
    "│   ├── run_v5_matrix.sh            # 本报告主矩阵（B 协议）",
    "│   ├── run_v5A_matrix.sh           # 协议 A 敏感性矩阵",
    "│   ├── report.sh/.py               # 汇总表、图与 FINAL_REPORT.md",
    "│   ├── build_report.py / build_slides.py  # 生成本报告与 PPT",
    "│   ├── sig.py                      # 配对 McNemar 检验",
    "│   └── smoke.sh / make_smoke_data.py  # 轻量冒烟测试",
    "├── outputs/                        # 结果与合成集（gitignored）",
    "├── data/                           # 原始数据（gitignored）",
    "├── final/                          # 本报告、PPT 与图",
    "├── README.md / requirements.txt",
    "└── .gitignore",
]
for line in mono:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(line)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    rpr = r._element.get_or_add_rPr()
    rpr.get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")
para(doc, "复现步骤（在项目根目录、已配置好环境后）：")
for cmd in [
    "bash scripts/prepare_data.sh",
    "bash scripts/download_models.sh",
    "python scripts/generate.py --prompt-set style --per-combo 300 --out outputs/gen_style300 --gpu 3",
    "bash scripts/run_v5_matrix.sh 3",
    "bash scripts/report.sh --root outputs/s3_v5",
    "python scripts/sig.py --root outputs/s3_v5 --pair diff_style:erm --pair diff_style:dup",
]:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.left_indent = Cm(0.5)
    r = p.add_run(cmd)
    r.font.name = "Consolas"
    r.font.size = Pt(9)
para(doc, "说明：run_v5_matrix.sh 接收 GPU 编号并调用 run_s3.sh；所有 run 的配置、随机种子、结果与测试集预测"
          "都已保存，本报告中的表格可由 outputs/s3_v5 重新生成。")

doc.add_heading("参考文献", level=1)
refs = [
    "[1] Rombach R, Blattmann A, Lorenz D, et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR, 2022.",
    "[2] Sagawa S, Koh P W, Hashimoto T B, et al. Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization. ICLR, 2020.",
    "[3] Liu E Z, Haghgoo B, Chen A S, et al. Just Train Twice: Improving Group Robustness without Training Group Information. ICML, 2021.",
    "[4] Wah C, Branson S, Welinder P, et al. The Caltech-UCSD Birds-200-2011 Dataset. Caltech, 2011.",
    "[5] Koh P W, Sagawa S, Marklund H, et al. WILDS: A Benchmark of in-the-Wild Distribution Shifts. ICML, 2021.",
    "[6] Cubuk E D, Zoph B, Shlens J, et al. RandAugment: Practical Automated Data Augmentation with a Reduced Search Space. NeurIPS, 2020.",
]
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    r = p.add_run(ref)
    r.font.size = Pt(9)

# ---- appendix ----
doc.add_page_break()
doc.add_heading("附录 A  每种子最差组精度明细（B 协议）", level=1)
rows = []
for k in ORDER:
    if k in SB:
        rows.append([LABELS[k]] + [f"{w*100:.2f}" for w in SB[k]["worst_seeds"]])
add_table(doc, ["方法", "seed 0", "seed 1", "seed 2"], rows, font=9)
caption(doc, "表 A1  v5（B 协议）每个种子的 worst-group 精度（%）")
doc.add_heading("附录 B  结果文件", level=1)
para(doc, "outputs/s3_v5/runs/<run>_s<seed>.json：每个 run 的 acc、worst_group、四组精度、best_epoch（部分含 dro_q）；"
          "outputs/s3_v5/preds/<run>_s<seed>.npz：测试集 y、pred、group；"
          "outputs/s3_v5/summary.json：汇总；outputs/s3_v5/FINAL_REPORT.md：自动生成的表与判定；"
          "outputs/s3_v5/fig_*.png：图。A 协议结果在 outputs/s3_v5A/，结构相同。")
para(doc, "本报告由 scripts/build_report.py 根据上述结果文件生成；PPT 由 scripts/build_slides.py 生成。")

doc.save(FINAL / "DiffBird_v5_课程大作业报告.docx")
print("saved report")
