# DiffBird

**Diffusion-generated counterfactual augmentation for background spurious correlations.**

用预训练 Stable Diffusion v1.5 文生图生成训练集中的稀有反事实组合（水鸟@陆地、陆鸟@水面），
作为额外样本训练 ResNet-50，以缓解 Waterbirds 上的背景虚假相关（background shortcut）。

课程大作业 · 第十单元（扩散模型）应用研究 · 最终版 v5

---

## 结果速览

B 协议：ImageNet 归一化 + 按验证集 worst-group 选模，3 个种子（0/1/2）均值。
数据：4,795 真实训练图 + 600 合成图（两种组合各 300 张，占 12.5%）。

| 方法 | 额外数据 | 平均精度 | worst-group |
|---|---|---|---|
| ERM | 无 | 86.16 | 70.04 |
| Diff（base prompt） | base 合成 600 | 87.75 | 69.26 |
| **DiffBird（style）** | style 合成 600 | 87.21 | **73.02** |
| DiffBird（style，150/组） | style 合成 300 | 87.27 | 72.59 |
| Dup 对照 | 真实图复制 600 | 86.73 | 70.46 |
| RandAug 对照 | 真实图增强 600 | 86.67 | 70.66 |
| WrongLabel 对照 | base 合成 600、标签翻转 | 84.23 | 63.29 |
| GroupDRO（用组标签） | 无 | 91.65 | 83.83 |
| DiffBird+DRO-fix | base 合成 600 + 组权重修正 | 89.73 | 80.06 |

- DiffBird（style）相比 ERM：**worst-group +3.0 pt**；相比 Dup / RandAug：**+2.6 / +2.4 pt**。
- style prompt 相比 base prompt：**+3.8 pt**（69.26 → 73.02）。
- WrongLabel 翻标签后掉到 63.29，说明收益不是“任意合成图”，而是标签与内容的对应。
- 平均精度与最差组存在取舍：base prompt 的平均精度更高而 worst 更低。
- group 精度：增益集中在 G2（水鸟@陆地）73.9 vs 70.0，G1 76.7 vs 75.0。

A 协议（只按 val_acc 选模，训练与选模全程不用组标签）作为敏感性分析：

| 方法 | 平均精度 | worst-group |
|---|---|---|
| ERM | 87.80 | 62.62 |
| Diff（base） | 88.80 | 65.16 |
| DiffBird（style） | 89.34 | 66.56 |
| DiffBird（style，150/组） | 88.46 | 67.71 |
| Dup | 88.40 | 65.58 |
| RandAug | 88.64 | 64.38 |
| WrongLabel | 87.22 | 57.48 |

完整结果、显著性检验（G2 上的配对 McNemar）与讨论见 `final/` 中的报告与 PPT。

---

## 项目结构

```
DiffBird/
├── configs/s3.yaml             # 生成 / 训练 / 默认 runs 配置
├── src/u10/
│   ├── __init__.py             # 路径与缓存隔离（HF_HOME / TORCH_HOME / PIP 缓存等）
│   ├── data.py                 # Waterbirds 读取与数组数据集
│   ├── train.py                # 模型、训练循环、GroupDRO、评估、选模
│   ├── utils.py                # 配置、seed、日志、设备
│   ├── gen/t2i.py              # Stable Diffusion 文生图（base / style prompt 组）
│   └── studies/
│       ├── common.py           # DataLoader、汇总
│       └── s3_spurious.py      # 主实验：生成 / 对照 / 训练 / 评测
├── scripts/
│   ├── env.sh / setup.sh                  # 环境变量、依赖安装
│   ├── prepare_data.sh/.py                # 下载并转换 Waterbirds
│   ├── download_models.sh/.py             # 下载 Stable Diffusion v1.5
│   ├── generate.py                        # 生成指定 prompt 组的合成集
│   ├── run_s3.sh                          # 单次实验入口（支持 --set 覆盖）
│   ├── run_v5_matrix.sh                   # 主矩阵（B 协议）
│   ├── run_v5A_matrix.sh                  # 协议 A 敏感性矩阵
│   ├── report.sh/.py                      # 汇总表、图、FINAL_REPORT.md
│   ├── build_report.py / build_slides.py  # 生成 final/ 中的报告与 PPT
│   ├── sig.py                             # 配对 McNemar 检验
│   └── smoke.sh / make_smoke_data.py      # CPU 冒烟测试
├── outputs/                    # 结果与合成集（gitignored）
│   ├── syn_base/               # 3000 张 base 合成图（1500/组合）
│   ├── gen_style300/           # 600 张 style 合成图（300/组合）
│   ├── s3_v5/                  # B 协议结果（runs / preds / 图 / FINAL_REPORT.md）
│   └── s3_v5A/                 # A 协议结果
├── data/                       # 原始数据（gitignored）
├── final/                      # 报告、PPT 与图（可整体移走）
├── requirements.txt
└── .gitignore
```

## 环境

- Python 3.13，PyTorch 2.6.0+cu124，torchvision 0.21.0+cu124
- diffusers / transformers / accelerate / safetensors / datasets / matplotlib
- 训练：NVIDIA RTX 4090（24 GB）

```bash
bash scripts/setup.sh          # 创建/安装依赖（见脚本）
bash scripts/prepare_data.sh   # 下载 Waterbirds 并转换为数组
bash scripts/download_models.sh  # 下载 stable-diffusion-v1-5
```

## 复现

```bash
# 生成 style 合成集（GPU 3）
python scripts/generate.py --prompt-set style --per-combo 300 \
  --out outputs/gen_style300 --gpu 3

# 主矩阵（GPU 3），约 27 个 run；结果写到 outputs/s3_v5
bash scripts/run_v5_matrix.sh 3

# 汇总 + 出图
bash scripts/report.sh --root outputs/s3_v5

# 显著性检验（G2 上的配对 McNemar，逐种子）
python scripts/sig.py --root outputs/s3_v5 \
  --pair diff_style:erm --pair diff_style:dup --pair diff_style:randaug

# 协议 A（敏感性分析，可选）
bash scripts/run_v5A_matrix.sh 3
```

`run_v5_matrix.sh` 的第二个参数可指定输出目录（默认 `outputs/s3_v5`），例如验证重跑：
`bash scripts/run_v5_matrix.sh 3 outputs/s3_v5_verify`。

所有 run 的结果在 `outputs/<dir>/runs/<run>_s<seed>.json`，测试集预测在 `preds/`。
每个 run 保存 `acc`、`worst_group`、四组精度、`best_epoch`（部分含 `dro_q`）。

## 方法要点

1. **生成**：SD v1.5，fp16，25 步，CFG 7.5，512×512 → 224×224；无需分割/检测/对齐。
2. **Prompt**：`base`（通用 waterbird/landbird）与 `style`（6 个物种名轮换 +
   low resolution / cluttered background 风格词 + 互斥负向词）。
3. **对照**：Dup（同量真实复制）、RandAug（同量经典增强）、WrongLabel（同量合成图翻转标签）、
   GroupDRO（训练用组标签）、DiffBird+DRO-fix。
4. **DRO-fix**：合成样本仍参与梯度，但组权重 `q` 只由真实样本更新，避免易拟合的合成样本稀释组权重。
5. **评测**：平均精度、最差组精度、四组精度；G2 上逐种子配对 McNemar。
6. **选模协议**：B（val_worst_group，主结果）/ A（val_acc，全程不用组标签，敏感性分析）。

## 已知限制

- 仅 Waterbirds、ResNet-50、Stable Diffusion v1.5；3 个种子。
- 最差组测试集仅 642 张；部分对比（如 style vs ERM 的某个种子）为边缘显著。
- 主协议 B 在验证选模时使用组标签（训练阶段不用）。
- WrongLabel 与 DRO-fix 使用 base 合成集（非 style）；style 的翻标签对照未运行。
- 选择偏差：style 是在若干 prompt/比例变体中事后选出的最佳变体之一；report 中保留了全部对照。
- 尚未做背景翻转测试 / Grad-CAM 等机制验证。

## 交付物

`final/` 下包含最终报告、PPT 与图；详见 `final/README.md`。

- `final/DiffBird_v5_课程大作业报告.docx`（13 页）
- `final/DiffBird_v5_汇报.pptx`（15 页，含讲稿备注）
- `final/figures/`（4 张图）
