# InterNeg 多模态学习期末项目

本项目复现并改进 Xu 等人在 CVPR 2026 发表的 **InterNeg**（*Mind the Way You Select Negative Texts: Pursuing the Distance Consistency in OOD Detection with VLMs*），在 CLIP ViT-B/16 上完成了 **OpenOOD Near-OOD**、**OpenOOD Far-OOD** 与传统 **Four-OOD** 三大基准（共 7 个 OOD 数据集）的全量评测与模块消融。

[论文](https://arxiv.org/html/2603.02618v3) · [上游代码说明](./InterNeg/README.md) · [实验日志](./research/EXPERIMENT_LOG.md) · [全基准结果汇总 CSV](./research/outputs/full_benchmarks/summary_all_benchmarks.csv)

---

## 改进方法

所有改进均以**独立开关、默认关闭（= 100% 原版 InterNeg）**的形式模块化接入。基于对原版静态词库与动态反演过程的系统诊断，核心改进包含两点：

### 1. 静态侧：贪心语义去冗余（`hard75`）
- **问题发现**：原版按相对 ImageNet 1000 类原型的平均相似度差值降序选词，等价于向单一反中心方向投影，导致选出的 1,709 个名词中有 **76.1%** 被语义高度重复的植物词占据（词库内最近邻余弦均值高达 `0.857`），冷启动阶段对纹理、日常物体等 OOD 覆盖不足。
- **改进实现**：保留原版安全初筛（`all(cos < can_cos_id)`）与词性划分（291 形容词 / 1,709 名词），在按原版距离降序选词时跳过与已选负词余弦相似度超过阈值 $\tau = 0.75$ 的冗余候选词。选词后植物词占比降至 **61.6%**，词库内最近邻余弦均值降至 **`0.734`**。
- **代码位置**：`InterNeg/openood/networks/negative_text_selection.py`（通过 `dedup_tau_adj` / `dedup_tau_noun` 开启；同文件亦提供 MMR 软去重 `static_mmr_alpha` 供对照）。

### 2. 动态侧：因果去自评分（`D1: causal`）
- **问题发现**：原版在当前 batch 触发 OTI 文本反演并把新伪词加入动态库后，立刻用更新后的库对**同一 batch**重新打分。被误触发的 ID 图像会与自己刚拟合出的伪词高度相似，把自身 ID 置信度直接压至 `0.0000`（NINCO 上全体 ID 最低 5% 分位跌至 `0.0016`），严重拖累 AUROC 与 AUPR_OUT。
- **改进实现**：当前 batch 直接使用**历史动态库**输出最终分数，随后再对本批低于阈值（`< 0.35`）的样本执行 OTI 反演并更新动态库供后续 batch 使用。**零超参**、消除自评分泄露，且省去了同批二次全库打分的计算开销。
- **代码位置**：`InterNeg/openood/postprocessors/oneoodprompt_postprocessor.py`（通过 `dyn_self_score_mode: causal` 开启；另提供 `mask_self` 与小 $k$ 近邻共鸣重排模块 `InterNeg/openood/postprocessors/dynamic_bank_selection.py` 供消融对照）。

### 3. 工程无损优化
- **静态距离缓存**：在 `OneOodPromptDevelopPostprocessor` 中缓存预计算 `.pth` 文件的 `cos_sim_id`，避免每个 batch 重复读取 280 MB 磁盘文件。
- **显存安全分块**：当单批触发 OTI 样本数超过 48 时，采用数学等价的微批次梯度累加（`oti_chunk=48`），将 RTX 4060 (8 GB) 峰值显存稳定在 ~3–4 GB，避免共享内存换页降速。

---

## 实验结果对比（CLIP ViT-B/16，`seed=0`）

> 所有实验的 ID 分类精度（ImageNet Val Top-1 ACC）均保持 **`66.80%`**（零损失）。

### 1. 三大基准平均分总览

| 基准 | 数据集组成（`group_num`） | 论文原文 (AUROC ↑ / FPR95 ↓) | 本地复现原版 (AUROC ↑ / FPR95 ↓) | **我们 `hard75 + D1`** (AUROC ↑ / FPR95 ↓) | 相比同环境复现 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **OpenOOD Near-OOD** | NINCO + SSB-hard (`g=1`) | 82.20 / 65.43 | 81.83 / 66.44 | **83.28 / 64.05** | **+1.45 / -2.39** |
| **OpenOOD Far-OOD** | OpenImage-O + Textures + iNaturalist (`g=5`) | 96.71 / 16.96 | 96.16 / 20.01 | **96.91 / 15.83** | **+0.75 / -4.18** |
| **传统 Four-OOD（表 1）** | SUN + Places + iNaturalist + Textures (`g=5`) | 97.43 / 14.04 | 97.54 / 13.28 | **97.73 / 12.00** | **+0.19 / -1.28** |

### 2. OpenOOD Near-OOD 明细（`group_num=1`）

| 数据集 | 方法 | AUROC ↑ | FPR@95 ↓ | AUPR_IN ↑ | AUPR_OUT ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `NINCO` | 论文原文 | 84.16 | 60.90 | — | — |
| `NINCO` | 本地复现原版 (`orig`) | 83.47 | 63.27 | 97.19 | 36.91 |
| `NINCO` | **`hard75 + D1`** | **85.86 (+2.39)** | **59.36 (-3.91)** | **97.57** | **59.10 (+22.19)** |
| `SSB-hard` | 论文原文 | 80.24 | 69.96 | — | — |
| `SSB-hard` | 本地复现原版 (`orig`) | 80.19 | 69.60 | 78.08 | 78.79 |
| `SSB-hard` | **`hard75 + D1`** | **80.70 (+0.51)** | **68.73 (-0.87)** | **78.47** | **82.11 (+3.32)** |
| **Near-OOD 平均** | 本地复现原版 (`orig`) | 81.83 | 66.44 | 87.64 | 57.85 |
| **Near-OOD 平均** | **`hard75 + D1`** | **83.28 (+1.45)** | **64.05 (-2.39)** | **88.02** | **70.61 (+12.76)** |

### 3. OpenOOD Far-OOD 明细（`group_num=5`）

| 数据集 | 方法 | AUROC ↑ | FPR@95 ↓ | AUPR_OUT ↑ |
| :--- | :--- | :---: | :---: | :---: |
| `OpenImage-O` | 本地复现原版 (`orig`) | 92.13 | 39.54 | 85.21 |
| `OpenImage-O` | **`hard75 + D1`** | 93.18 (+1.05) | **35.10 (-4.44)** | 86.68 |
| `OpenImage-O` | `hard75 + D1 + D2` | **93.21 (+1.08)** | 35.25 (-4.29) | **86.74** |
| `Textures` | 本地复现原版 (`orig`) | 96.54 | 20.13 | 86.30 |
| `Textures` | **`hard75 + D1`** | **97.76 (+1.22)** | **11.98 (-8.15)** | **89.28** |
| `Textures` | `hard75 + D1 + D2` | 97.69 (+1.15) | 12.40 (-7.73) | 89.02 |
| `iNaturalist` | 本地复现原版 (`orig`) | **99.82** | **0.37** | **99.35** |
| `iNaturalist` | `hard75 + D1` | 99.79 (-0.03) | 0.42 (+0.05) | 99.31 |
| `iNaturalist` | `hard75 + D1 + D2` | 99.77 (-0.05) | 0.45 (+0.08) | 99.26 |
| **Far-OOD 平均** | 本地复现原版 (`orig`) | 96.16 | 20.01 | 90.29 |
| **Far-OOD 平均** | **`hard75 + D1`** | **96.91 (+0.75)** | **15.83 (-4.18)** | **91.76** |
| **Far-OOD 平均** | `hard75 + D1 + D2` | 96.89 (+0.73) | 16.03 (-3.98) | 91.67 |

### 4. 传统 Four-OOD 明细（`group_num=5`，论文表 1）

| 数据集 | 本地复现原版 (AUROC ↑ / FPR95 ↓) | **`hard75 + D1`** (AUROC ↑ / FPR95 ↓) | `hard75 + D1 + D2` (AUROC ↑ / FPR95 ↓) |
| :--- | :---: | :---: | :---: |
| `SUN` | **98.74 / 6.66** | 98.57 / 7.01 | 98.53 / 7.18 |
| `Places` | **95.05 / 25.94** | 94.79 / 28.59 | 94.74 / 29.53 |
| `iNaturalist` | **99.82 / 0.37** | 99.79 / 0.42 | 99.77 / 0.45 |
| `Textures` | 96.54 / 20.13 | **97.76 / 11.98** | 97.69 / 12.40 |
| **Four-OOD 平均** | 97.54 / 13.28 | **97.73 / 12.00** | 97.68 / 12.39 |

### 5. NINCO 模块归因消融（官方完整管线，`group_num=1`）

| 实验配置 | AUROC ↑ | FPR@95 ↓ | AUPR_IN ↑ | AUPR_OUT ↑ | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 官方原版 (`orig`) | 83.47 | 63.27 | 97.19 | 36.91 | 基线 |
| `+ 静态硬去重 (hard75)` | 84.35 (+0.88) | **58.41 (-4.86)** | 97.43 | 36.87 (-0.04) | 显著压低难 OOD 尾部 |
| `+ 动态去自评分 (D1)` | 85.25 (+1.78) | 64.75 (+1.48) | 97.35 | 59.55 (+22.64) | 消除 ID 自评分砸零 |
| **`+ hard75 + D1`（推荐主方法）** | **85.86 (+2.39)** | **59.36 (-3.91)** | **97.57** | 59.10 (+22.19) | **双模块互补，全指标综合最优** |
| `+ hard75 + D1 + D2 (k=5, β=0.5)` | 85.75 (+2.28) | 61.68 (-1.59) | 97.50 | **60.19 (+23.28)** | 动态库提纯但略抬高难 OOD 尾部 |

---

## 环境配置与复现步骤

### 1. 安装依赖

本项目使用 Python 3.8.2。在准备好的环境中从仓库根目录执行：

```bash
python -m pip install -r requirements.txt
```

[依赖清单](./requirements.txt) · [上游安装说明](./InterNeg/README.md#dependencies-and-installation)

### 2. 准备数据与预计算文件

下载 ImageNet 2012 验证集及 OOD 数据集，ImageNet 验证集平铺于 `InterNeg/data/datasets/Imagenet/val/`。下载作者预计算文件放至 `InterNeg/data/txtfiles_output/ViT-B/16_wordnet_imagenet_cossim_dedup.pth`（[下载链接](https://drive.google.com/file/d/1BCRNXvZTlEwLE1UCcKuuTUGEmfZtUwlg/view)），CLIP 权重位于 `InterNeg/data/checkpoints/ViT-B-16.pt`（或自动下载）。

| 数据集 | 配置文件 | `data_dir` | 相对 `data_dir` 的图像路径 |
| :--- | :--- | :--- | :--- |
| ImageNet Val (ID) | 通用 | `./data/datasets` | `Imagenet/val/ILSVRC2012_val_*.JPEG` |
| SUN | `imagenet_traditional_four_ood.yml` | `./data/datasets/SUN` | `images/*.jpg` |
| Places | `imagenet_traditional_four_ood.yml` | `./data/datasets/Places` | `images/*.jpg` |
| iNaturalist | `imagenet_traditional_four_ood.yml` / `far.yml` | `./data/datasets/iNaturalist` | `images/*.jpg` |
| Textures (DTD) | `imagenet_traditional_four_ood.yml` / `far.yml` | `./data/datasets/dtd/images` | `<类别目录>/*.jpg` |
| OpenImage-O | `imagenet_openood_far.yml` | `./data/datasets` | `openimage_o/*.jpg` |
| NINCO | `imagenet_openood_near.yml` | `./data/datasets/NINCO` | `<类别目录>/*.jpg` |
| SSB-hard | `imagenet_openood_near.yml` | `./data/datasets` | `ssb_hard/...` |

### 3. 运行命令

**原版 Four-OOD 复现**：

```bash
cd InterNeg
bash scripts/ood/interneg/imagenet_four.sh
```

**改进版（`hard75 + D1`）单命令行复现**（示例：OpenOOD Near-OOD，无外置缓存时会自动实时编码候选词）：

```bash
cd InterNeg
python main.py \
  --config configs/datasets/imagenet/imagenet_openood_near.yml \
           configs/networks/fixed_clip.yml \
           configs/pipelines/test/test_fsood.yml \
           configs/preprocessors/base_preprocessor.yml \
           configs/postprocessors/mcm.yml \
           ../research/configs/hard75_d1_causal.yml \
  --dataset.test.batch_size 256 --ood_dataset.batch_size 256 \
  --dataset.num_classes 3000 --ood_dataset.num_classes 3000 \
  --evaluator.name ood_clip_tta \
  --network.name fixedclip_inter_negoodprompt \
  --network.backbone.ood_number 2000 --network.backbone.name ViT-B/16 \
  --network.backbone.text_prompt nice --network.backbone.text_center True \
  --network.pretrained False \
  --postprocessor.APS_mode False --postprocessor.name oneoodpromptdevelop \
  --postprocessor.postprocessor_args.group_num 1 \
  --postprocessor.postprocessor_args.random_permute True \
  --postprocessor.postprocessor_args.extra_text_length 2000 \
  --postprocessor.postprocessor_args.thres 0.35 \
  --postprocessor.postprocessor_args.tau 1.0 \
  --postprocessor.postprocessor_args.in_score sum \
  --num_gpus 1 --num_workers 4 --seed 0 --merge_option merge \
  --output_dir ../research/outputs/full_benchmarks/ --mark hard75_d1_near
```

（跑 Far-OOD 或 Four-OOD 时只需将首行数据集配置换为 `imagenet_openood_far.yml` 或 `imagenet_traditional_four_ood.yml`，并将 `group_num` 设为 `5`。）

---

## 目录说明

- `InterNeg/`：上游仓库及默认关闭的模块化改进代码。
- `research/configs/`：各改进组合与单数据集的叠加 YAML 配置。
- `research/scripts/`：特征缓存提取、离线诊断、单因子验证与跨基准断点续跑脚本。
- `research/outputs/`：完整评测输出（`full_benchmarks/`、`ninco_ablation/`、`step1_probe/`、`offline_diagnostics/`）。
- `research/EXPERIMENT_LOG.md`：按实验编号记录的完整探索与消融日志。
