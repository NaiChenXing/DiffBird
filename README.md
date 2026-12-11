# DiffBird · 用扩散模型生成反事实样本，削弱 Waterbirds 背景捷径

> **DiffBird** — Diffusion-generated counterfactual birds for spurious-correlation debiasing

课程大作业（第十单元 · 扩散模型）。
研究“**用文生图模型生成反事实组合样本，能否让分类器不再依赖背景**”。

---

## 1. 问题：背景捷径

Waterbirds 是一个二分类数据集：鸟分**水鸟 / 陆鸟**，背景分**水面 / 陆地**。训练集里两者高度相关：

| 组 | 组合 | 训练集数量 | 测试集数量 |
|---|---|---|---|
| G0 | 陆鸟 · 陆地 | 3498 | 2255 |
| G1 | 陆鸟 · 水面 | 184 | 2255 |
| G2 | **水鸟 · 陆地** | **56** | 642 |
| G3 | 水鸟 · 水面 | 1057 | 642 |

模型只要学会“看背景”就能在平均精度上拿到 95% 以上，但在只有 56 张训练图的 G2 上会崩。
这就是**虚假相关（spurious correlation）**：背景是捷径，不是因果特征。

**研究问题**：如果训练集里出现“水鸟站在陆地”“陆鸟站在水面”的样本，模型会不会被迫去看鸟本身？

## 2. 方法：生成反事实组合

我们不让模型去“编辑”某张具体图片（那需要保持身份、光照、透视一致，属于可控编辑，难度高得多），
而是**直接生成**两种稀有组合：

| 标签 | 目标背景 | prompt |
|---|---|---|
| waterbird | land | a photo of a waterbird standing on green grass, dry land, meadow, natural habitat, realistic photograph |
| landbird | water | a photo of a landbird standing in shallow water, lake surface, wetland, reflections, realistic photograph |

- 模型：Stable Diffusion 1.5（fp16），25 步，CFG 7.5
- 每个组合 1500 张，共 3000 张，统一缩到 224×224
- 负向提示：`text, watermark, letters, signature, blurry, low quality, cartoon, painting, deformed`

这样得到的样本标签由 prompt 决定（我们**知道**它是水鸟/陆鸟），背景由 prompt 决定，不需要分割、检测或任何对齐。

## 3. 整体流程

```
                      scripts/prepare_data.sh
                              │
                              ▼
                 data/waterbirds/{train,val,test}_{x,y,place}.npy
                              │
        ┌─────────────────────┴──────────────────────┐
        │                                            │
        ▼                                            ▼
 src/u10/gen/t2i.py                        src/u10/data.py
 生成 3000 张反事实图                        加载 npy、拼真实+合成
 (syn_x / syn_y / syn_place)                返回 (图像, 标签, 组)
        │                                            │
        └─────────────────────┬──────────────────────┘
                              ▼
                 src/u10/studies/s3_spurious.py
                 训练 6 组配置 × 2 个种子
                              │
                              ▼
                 outputs/s3_v3/runs/*.json
                              │
                              ▼
                  scripts/report.py
        总表 + 对比 + 结论判定 + 3 张图
```

### 3.1 数据层（`src/u10/data.py`）

- `prepare_waterbirds()`：从 HF 下载，转成 uint8 npy（图像 224×224×3、标签、背景位置）。
- `load_waterbirds(split)`：返回 `(x, y, place, group)`，其中 `group = y * 2 + place`。
- `ArrayWithGroups`：PyTorch Dataset，`__getitem__` 返回 `(图像张量, 标签, 组 id)`。
  组 id 只在训练 GroupDRO / 分组评测时用到。

### 3.2 生成层（`src/u10/gen/t2i.py`）

- `T2IGenerator`：封装 `AutoPipelineForText2Image`，固定 512 生成后缩到 224。
- `generate_counterfactual()`：对两条 prompt 各生成 `per_combo` 张，写出：
  - `syn_x.npy`：图像 (N, 224, 224, 3)
  - `syn_y.npy`：标签（0=陆鸟，1=水鸟）
  - `syn_place.npy`：背景（0=陆地，1=水面）
  - `syn_meta.json`：生成参数与总数（用于判断是否需要重新生成）

### 3.3 实验层（`src/u10/studies/s3_spurious.py`）

1. 读配置，准备数据，切分 smoke 模式。
2. 检查 `syn/syn_meta.json` 的 `n` 是否等于 `per_combo * 2`；不一致才重新生成（**幂等**）。
3. 拼训练集：真实 4795 + 合成 3000；同时构造 `dup` 对照集（真实 + 复制真实图 3000 张）。
4. 依次训练 6 组配置：`erm`、`jtt`、`diff`、`dup`、`groupdro`、`diff_dro`。
5. 每组训练完在 test 上评测，写 `runs/{run}_s{seed}.json`（acc、worst_group、四组精度）。

**断点续跑**：`runs/*.json` 已存在的组合/种子直接跳过。

### 3.4 训练层（`src/u10/train.py`）

- `build_model()`：ResNet-50（ImageNet 预训练），替换分类头为 2 类。
- `fit()`：SGD（momentum 0.9, nesterov）、余弦学习率、AMP、按验证精度保留最优权重。
- `GroupDROLoss`：维护组权重 `q`，按组损失 `exp(η·L_g)` 更新并归一化，最小化加权损失。
- `evaluate()`：返回平均精度、每类精度、四组精度、worst-group。

### 3.5 汇总层（`scripts/report.py`）

一条命令完成：

1. 读 `runs/*.json`，按固定顺序（ERM → JTT → Diff → Dup → GroupDRO → Diff+DRO）汇总。
2. 计算 Δworst vs ERM，以及四组关键对比：
   - 本方法 vs ERM（有没有用）
   - 本方法 vs JTT（都不用组标签）
   - 本方法 vs GroupDRO（用组标签的上界）
   - **本方法 vs Dup（判定增益来源）**
3. 自动裁决：
   - `|Diff − Dup| < 1 pt` → 增益主要来自数据量
   - `Diff − Dup ≥ 1 pt` → 反事实内容有额外贡献
   - `Diff < Dup` → 合成数据反而更差
4. 写出 `FINAL_REPORT.md`、`fig_compare.png`、`fig_groups.png`、`fig_samples.png`。

## 4. 实验设计

| 组 | 训练集 | 说明 | 用组标签 |
|---|---|---|---|
| `erm` | 真实 | 普通 ERM，下界 | 否 |
| `jtt` | 真实 | Just-Train-Twice：先训 10 epoch，错分样本加权 3× 再训 | 否 |
| `diff` | 真实 + 合成 | **本方法** | 否 |
| `dup` | 真实 + 复制真实图 | **对照**：样本量相同，但没有反事实内容 | 否 |
| `groupdro` | 真实 | 按组损失动态加权（η=0.01），上界 | 是 |
| `diff_dro` | 真实 + 合成 | 本方法 + GroupDRO | 是 |

`dup` 是关键对照：如果它和 `diff` 一样好，说明增益只来自“数据变多”；
只有 `diff` 明显超过它，才能说明反事实内容有用。

## 5. 环境与依赖

```bash
bash scripts/setup.sh
```

- 在工作区创建 conda 环境 `.conda`（Python 3.13）
- torch 2.6.0+cu124 / torchvision 0.21.0+cu124 由 pip 从 CUDA wheel 源安装
- 其余依赖见 `requirements.txt`
- `HOME` 重定向到 `.home`，所有缓存（HF / torch / pip / conda）都在 `.cache` 内，不写用户主目录

## 6. 数据与权重

```bash
bash scripts/prepare_data.sh     # Waterbirds → data/waterbirds/*.npy
bash scripts/download_models.sh  # 预取 SD 1.5（约 2 GB，可选）
```

| 资源 | 位置 | 大小 |
|---|---|---|
| Waterbirds npy | `data/waterbirds/` | 1.7 G |
| SD 1.5 权重 | `.cache/hf/` | 约 6 G（含 fp32 冗余） |
| ResNet-50 预训练 | `.cache/torch/` | 98 M |

## 7. 运行

```bash
# 0) CPU 自检（假数据，1 分钟）
bash scripts/smoke.sh

# 1) 先看 16 张样图（首次会下模型）
bash scripts/run_s3.sh 3 --set gen.per_combo=8 --set 'runs=[]' --out outputs/s3_probe
bash scripts/report.sh --root outputs/s3_probe

# 2) 正式实验（6 组 × 2 种子，约 1.5 小时）
bash scripts/run_s3.sh 3 --out outputs/s3_v3

# 3) 总表 + 图 + 结论
bash scripts/report.sh --root outputs/s3_v3
```

- 第一个参数是 GPU 编号（0–3），内部用 `torch.cuda.set_device()`，不影响其他进程
- 中断后重跑同一条命令即可续跑
- 进度：`tail -f outputs/s3_v3/log.jsonl`

## 8. 配置（`configs/s3.yaml`）

| 字段 | 默认 | 含义 |
|---|---|---|
| `gen.model` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 文生图模型 |
| `gen.per_combo` | 1500 | 每个稀有组合生成多少张 |
| `gen.steps` | 25 | 采样步数 |
| `gen.guidance` | 7.5 | CFG 强度 |
| `gen.batch` | 8 | 生成 batch |
| `gen.enabled` | true | 关掉后只用真实数据（smoke 用） |
| `train.arch` | resnet50 | 主干 |
| `train.epochs` | 30 | 训练轮数 |
| `train.batch` | 64 | batch size |
| `train.lr` | 1e-3 | 学习率 |
| `train.seeds` | [0, 1] | 随机种子 |
| `train.jtt_stage1_epochs` | 10 | JTT 第一阶段轮数 |
| `train.jtt_upweight` | 3.0 | JTT 错分样本权重 |
| `runs` | 6 组 | 要跑哪些配置 |

任意字段可用 `--set` 临时覆盖，如 `--set gen.per_combo=500 --set 'train.seeds=[0]'`。

## 9. 产物

```
outputs/s3_v3/
  runs/{run}_s{seed}.json    每次训练：acc / worst_group / 四组精度
  syn/syn_{x,y,place}.npy    合成图像、标签、背景
  syn/syn_meta.json          生成参数
  FINAL_REPORT.md            总表 + 对比 + 结论判定
  fig_compare.png            基线/本方法/对照 对比图
  fig_groups.png             四组精度热图
  fig_samples.png            生成样本
  log.jsonl                  运行日志
```

## 10. 当前结果（2 种子均值）

| 组 | 平均精度 | worst-group | Δ vs ERM |
|---|---|---|---|
| ERM | 87.78 | 61.21 | — |
| JTT | 88.18 | 64.41 | +3.2 |
| **Diff（本方法）** | 88.25 | **66.67** | **+5.5** |
| Dup（对照） | 88.46 | 63.79 | +2.6 |
| GroupDRO | 93.37 | 73.83 | +12.6 |
| Diff+DRO | 88.46 | 64.95 | +3.7 |

结论：总增益 5.5 pt 中约 2.6 pt 来自数据量、2.9 pt 来自反事实内容
（`Diff` 比 `Dup` 高 2.9 pt，`Dup` 两种子方差仅 0.15，不太可能是噪声）。
完整分析见 `PROJECT_SUMMARY.md` 与 `outputs/s3_v3/FINAL_REPORT.md`。

## 11. 目录

```
.conda/  .home/  .cache/      环境与缓存（隔离）
.smoke_data/                  CPU 自检用的假数据（可随时删）
configs/s3.yaml               实验配置
data/waterbirds/              数据集 npy
outputs/s3_v3/                实验结果
scripts/
  env.sh                      激活 conda、设置缓存变量
  setup.sh                    一次性建环境
  prepare_data.sh/.py         下载并转换数据
  download_models.sh/.py      预取模型
  run_s3.sh                   主入口（选卡 + 传参）
  report.sh/.py               汇总与出图
  smoke.sh / make_smoke_data.py   CPU 自检
src/u10/
  __init__.py                 路径与缓存隔离
  utils.py                    种子、设备、配置、日志
  data.py                     数据集与 Dataset
  train.py                    ResNet / 训练 / GroupDRO / 评测
  gen/t2i.py                  文生图生成反事实样本
  studies/common.py           DataLoader、结果落盘
  studies/s3_spurious.py      主实验
```

## 12. 排错

| 现象 | 原因 / 处理 |
|---|---|
| `cuda_available: False` | 检查 GPU 是否可见；`--gpu` 只在 CUDA 可用时生效 |
| 生成阶段很慢 | 首次要下模型；之后 3000 张约 10 分钟（4090） |
| 显存不足 | 降低 `gen.batch`（默认 8），或 `--set train.batch=32` |
| 想换模型 | `--set gen.model=...`（SDXL 需同步调 `gen.steps`） |
| 结果重复 | 想重跑某组，先删对应 `runs/*.json`（同一目录会跳过已有结果） |

## 13. 局限

- 只有 2 个种子，`diff` 两 seed 的 worst 恰好相同（0.6667），建议补第 3 个种子确认。
- 合成样本占训练集 38%，比例偏高；10–20% 可能更稳。
- 生成的鸟是模型“想象”的通用鸟类，不是 Waterbirds 的具体物种。
- `diff_dro` 的负向交互只给出假设（合成样本稀释组损失），未做机制验证。
- 测试集 G2 只有 642 张，worst-group 的置信区间约 ±3.6 pt（95%）。
