# DiffBird v5 交付物

本目录包含最终版（v5）的课程报告与汇报 PPT，可整体移动。

- `DiffBird_v5_课程大作业报告.docx` — 完整报告（13 页：摘要、方法、结果、讨论、复现与附录）
- `DiffBird_v5_汇报.pptx` — 15 页汇报 PPT（16:9，每页带讲稿备注）
- `figures/` — 报告与 PPT 中的图
  - `fig_compare.png`：平均精度 / worst-group 对比
  - `fig_groups.png`：四个组的热图
  - `fig_samples.png`：base prompt 与 style prompt 生成样本对比
  - `fig_protocol.png`：B / A 两种选模协议的最差组对比

## 核心结果（B 协议：ImageNet 归一化 + val_worst_group 选模，3 种子）

| 方法 | 平均精度 | worst-group |
|---|---|---|
| ERM | 86.16 | 70.04 |
| Diff（base prompt） | 87.75 | 69.26 |
| **DiffBird（style）** | 87.21 | **73.02** |
| Dup 对照 | 86.73 | 70.46 |
| RandAug 对照 | 86.67 | 70.66 |
| WrongLabel 对照 | 84.23 | 63.29 |
| GroupDRO（组标签） | 91.65 | 83.83 |
| DiffBird + DRO-fix | 89.73 | 80.06 |

## A 协议（val_acc 选模，全程不用组标签）

| 方法 | 平均精度 | worst-group |
|---|---|---|
| ERM | 87.80 | 62.62 |
| Diff（base prompt） | 88.80 | 65.16 |
| DiffBird（style） | 89.34 | 66.56 |
| DiffBird（style，150/组） | 88.46 | 67.71 |
| Dup 对照 | 88.40 | 65.58 |
| RandAug 对照 | 88.64 | 64.38 |
| WrongLabel 对照 | 87.22 | 57.48 |

数据来源：`outputs/s3_v5/` 与 `outputs/s3_v5A/`。
