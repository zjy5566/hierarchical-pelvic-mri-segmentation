# 分层盆腔 MRI 分割

[English](README.md)

[![持续集成](https://github.com/zjy5566/hierarchical-pelvic-mri-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/zjy5566/hierarchical-pelvic-mri-segmentation/actions/workflows/ci.yml)
[![代码许可证：MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)

这是一个基于 PyTorch 的二维盆腔 MRI 分割流程。它以前列腺为重点，采用从粗到细的分割方式，支持深度监督、可选的层级引导和跨层一致性约束。

本项目实现的是**分层语义分割**。模型从单通道 MRI 切片中逐级预测更精细的标签，包括已标注前景、分组后的目标与危险区域，以及精细的前列腺移行区（TZ）和中央腺体（CG）掩膜。项目不涉及临床分级或分期。

<a href="assets/segmentation-comparison.jpg">
  <img src="assets/segmentation-comparison.jpg" alt="人工标注与第 3 层分割叠加图，依次展示基线、隐式层级、显式引导和加入一致性约束的模型" width="100%">
</a>

*一张选定 MRI 切片的第 3 层定性对比。红色表示 TZ，青色表示 CG。各列依次为人工标注、M0 基线、M1 隐式层级、M2 显式引导、M3 本文方法。该图仅展示模型输出的示例，不构成定量基准或临床性能证据。底层 MRI 来自 [Cross-institution Male Pelvic Structures](https://doi.org/10.5281/zenodo.7013610)，使用时请引用相关的 [Li 等人论文](https://doi.org/10.1016/j.media.2023.102935)。其中的医学图像像素不在本仓库的 MIT 许可证授权范围内。*

## 分割层级

同一张原始掩膜被重新映射为三个逐级细化的学习目标。

| 层级 | 输出类别 | 原始标签映射 | 目的 |
| --- | --- | --- | --- |
| **L1：粗定位** | 背景 / 已标注前景 | `0` / 任意 `> 0` 的值 | 定位已标注解剖结构的整体范围 |
| **L2：区域分组** | 背景 / Target / Danger | `4,5 → Target`；`7,8 → Danger` | 将保留的原始标签归为两个内部学习类别 |
| **L3：精细解剖分割** | 背景 / TZ / CG | `4 → TZ`；`5 → CG` | 区分最终的前列腺组织类别 |

官方数据集将标签 `1–8` 依次定义为膀胱、骨骼、闭孔内肌、移行区、中央腺体、直肠、精囊和神经血管束。L2 使用 **Danger** 作为标签 `7` 与 `8` 的内部组名，该名称没有临床风险分级含义。L2 和 L3 将表中映射范围以外的结构视为背景。

模型最精细的输出仅区分 TZ 和 CG，其余已标注结构只参与较粗层级的学习。

## 模型

<a href="assets/hierarchical-unet-architecture.jpg">
  <img src="assets/hierarchical-unet-architecture.jpg" alt="共享二维 U-Net，包含三个解码层分割头、跳跃连接、上采样和由粗到细的引导" width="100%">
</a>

*共享的二维 U-Net 在逐级提高分辨率的解码层生成 L1、L2、L3 的 logits。启用引导时，上一粗层级的 softmax 预测会先上采样，再与下一解码层的特征图拼接。这张由作者绘制的架构图采用仓库的 MIT 许可证分发。*

`DeepSupervisionUNet` 在同一个编码器—解码器中设置三个预测头。

1. L1 预测头从 `64 × 64` 的解码特征图中预测两个类别。
2. L1 概率可引导分辨率为 `128 × 128` 的 L2 三分类预测头。
3. L2 概率可继续引导分辨率为 `256 × 256` 的 L3 三分类预测头。
4. L1 和 L2 输出调整为输入分辨率，三个输出均以该分辨率返回，用于监督和评估。

训练目标由各层级的监督损失和一个显式的跨层约束组成。

```text
total = 0.2 × L1 + 0.5 × L2 + 1.0 × L3 + λ × consistency

L1          = Dice loss
L2, L3      = focal loss + Dice loss
consistency = MSE(P(L2 Target), P(L3 TZ) + P(L3 CG))
```

一致性项只约束 L2 和 L3，当前实现未设置独立的 L1–L2 一致性损失。

### 实验配置

| 配置 | 深度监督 | 由粗到细的引导 | L2–L3 一致性 |
| --- | :---: | :---: | :---: |
| **M0 Baseline（基线）** | 否 | 否 | 否 |
| **M1 Implicit（隐式层级）** | 是 | 否 | 否 |
| **M2 Guided（显式引导）** | 是 | 是 | 否 |
| **M3 Proposed（本文方法）** | 是 | 是 | 是 |

M0 使用 `BaseUNet` 直接预测 L3。M1–M3 使用同一个 `DeepSupervisionUNet` 架构，分别考察层级监督、显式引导和一致性惩罚项的作用。

## 快速开始

支持 Python **3.10–3.12**。

```bash
git clone https://github.com/zjy5566/hierarchical-pelvic-mri-segmentation.git
cd hierarchical-pelvic-mri-segmentation

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows 下可用以下命令激活环境。

```powershell
.venv\Scripts\Activate.ps1
```

程序会优先使用可用的 CUDA，其他情况下使用 CPU。以下命令可运行不依赖数据集的测试。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## 准备已获授权的数据

项目使用公开的 **Male Pelvic MR Dataset 2**，Zenodo 上的正式名称为 [Cross-institution Male Pelvic Structures](https://doi.org/10.5281/zenodo.7013610)。官方记录介绍了来自七项研究的 589 个 T2 加权 MRI 体积，以及八种盆腔结构的人工复核标注。数据集还提供 `trial.txt` 和 `institution.txt`，用于索引研究和机构。

Zenodo 记录要求注明相关研究 [Li 等人《Prototypical few-shot segmentation for cross-institution male pelvic structures with spatial registration》](https://doi.org/10.1016/j.media.2023.102935)。

数据集可公开下载。英文原文记录，Zenodo 页面的 **Rights → License** 字段未列出明确的许可证。公开可访问并不构成 MIT 授权或不受限制的再分发许可。请通过官方记录下载并保留署名，在使用或再分发前确认适用条款。

将配对的图像和掩膜 NIfTI 体积放入 `data/`。程序递归查找文件，文件名可用 `image` 或 `img` 标记图像，用 `mask`、`seg`、`segmentation` 或 `label` 标记掩膜，也支持来源数据所用的 `*_img.nii` / `*_mask.nii` 规则。也可以通过 `imagesTr/` 和 `labelsTr/` 等目录区分图像和掩膜。

```text
hierarchical-pelvic-mri-segmentation/
├── data/
│   ├── case001_image.nii.gz
│   ├── case001_mask.nii.gz
│   ├── case002_image.nii.gz
│   └── case002_mask.nii.gz
├── run.py
└── test.py
```

加载器移除图像或掩膜的角色标记，再按规范化的病例 ID 配对，避免按两份独立排序的列表逐项配对。遇到重复、无法分类或缺少配对的病例时，程序会停止并报告原因。程序会忽略 AppleDouble（`._*`）和 `__MACOSX` 文件。每一对文件都必须是形状一致、NIfTI 仿射矩阵数值匹配的三维体积，程序在扫描切片之前会验证这些条件。加载器不会对不同方向的体积执行重采样，因此请提前完成图像与掩膜的对齐。

### 预处理

- 以病例为单位，使用随机种子 `42` 将体积划分为约 70% 训练集、15% 验证集和 15% 测试集。
- 沿每个体积数组的最后一轴提取二维切片。
- 训练只使用含标注的切片，验证和测试保留所有切片。
- 将切片调整至 `256 × 256`。
- 将强度裁剪至第 `0.5–99.5` 百分位的范围，再进行 z-score 标准化，最后裁剪至 `[-5, 5]`。
- 训练时以 `0.8` 的概率应用旋转（`±5°`）、平移（`±15` 像素）和缩放（`0.9–1.1`）。

按默认的整数划分方式，至少需要七个配对体积，才能在验证集和测试集中各分配一个病例。如果所选划分会产生空集合，加载器会停止并给出处理提示。

代码使用数值标签。上述序列和标签定义来自官方数据集记录。准备 NIfTI 配对文件时，请沿用其标签映射。

## 训练

```bash
python run.py
```

默认只训练 **M0 Baseline**。可通过命令行指定路径、超参数、加载进程数、随机种子和实验配置。

```bash
python run.py \
  --data-dir data \
  --history-dir history \
  --epochs 50 \
  --batch-size 16 \
  --seed 42 \
  --experiments M0_Baseline M1_Implicit M2_Guided M3_Proposed
```

预置配置使用 Adam 优化器，学习率为 `1e-4`，批量大小为 `16`，训练 `50` 轮。`ReduceLROnPlateau` 监控验证集上的 L3 前景 Dice。每项实验的最佳检查点保存到 `history/`。

## 评估与可视化

```bash
python test.py \
  --data-dir data \
  --history-dir history \
  --output-dir test_results \
  --seed 42 \
  --experiments M0_Baseline M1_Implicit M2_Guided M3_Proposed
```

评估时从 `history/` 加载对应检查点，并输出各类别的 Dice 和 IoU，其中 L1 使用两个类别，L2 和 L3 使用三个类别。程序以确定性方式抽取最多十张测试切片，将 L3 叠加对比图保存至 `test_results/`。测试保留所有切片，因此抽样中可能包含纯背景图像。检查点的文件名包含实验名、学习率及训练轮数，训练和评估设置必须一致。

## 代码结构

| 路径 | 用途 |
| --- | --- |
| `data.py` | NIfTI 文件查找、病例划分、二维切片加载、数据增强、强度标准化和分层标签映射 |
| `model.py` | 基线 U-Net，以及支持可选预测引导的三头深度监督 U-Net |
| `utils.py` | Dice 和 IoU 指标、focal 和 Dice 损失、跨层一致性约束及结果绘图 |
| `run.py` | 实验设置、训练、验证、检查点保存以及学习率调度 |
| `test.py` | 检查点加载、定量评估和 L3 定性对比 |
| `tests/` | 使用合成数据检查 NIfTI 配对及验证逻辑，并对张量和模型运行冒烟测试 |
| `assets/` | 本页使用的架构图和定性分割图 |
| `.github/workflows/ci.yml` | 覆盖 Python 3.10–3.12 的无数据测试矩阵 |
| `ORIGINAL_SOURCE_CHECKSUMS.sha256` | 记录首次发布时源于课程项目的源文件校验值 |
| `SOURCE_CHECKSUMS.sha256` | 记录当前五个 Python 源文件的校验值 |

## 适用范围与局限

- 这是一个二维研究实现。
- 项目聚焦前列腺，精细标签仅覆盖部分盆腔结构。
- **Danger** 是 L2 中精囊和神经血管束的内部组名，不应解释为临床风险标签。
- 仓库不分发数据、模型检查点、完整定量结果和原始课程项目报告。
- 所展示的定性对比只有一个示例，无法据此判断泛化能力或统计上的优越性。
- 某个类别在切片中为空时，该类别的平滑分数为 `1`，解读按切片计算的平均分时需留意这一点。
- 该实现尚未经过临床验证，不得用于诊断或治疗决策。

<details>
<summary>源码出处与完整性</summary>

项目源于作者提交的项目文件夹中的五个 Python 文件。`ORIGINAL_SOURCE_CHECKSUMS.sha256` 保留首次发布时这些文件的字节级哈希。公开版本保留了原定的模型层级，并增加了稳健的病例 ID 配对、几何参数校验、可复现的实验控制与命令行接口，同时修正了 L1 的双类别评估流程。

可用以下命令验证当前版本。

```bash
shasum -a 256 -c SOURCE_CHECKSUMS.sha256
```

`ORIGINAL_SOURCE_CHECKSUMS.sha256` 用于核验首次发布的源码版本。当前分支的改进版文件使用不同的校验值。

</details>

## 数据与许可证

本仓库不分发公开的 Cross-institution Male Pelvic Structures NIfTI 数据，请通过官方 Zenodo 记录获取。仓库也不包含模型检查点、生成的结果目录、课程说明和完整报告。`assets/segmentation-comparison.jpg` 仅展示一项定性输出，既不构成可复用的医学数据集，也不授予底层 MRI 的使用权。作者原创的 `assets/hierarchical-unet-architecture.jpg` 属于采用 MIT 许可证分发的项目文档。

独立创作的代码、测试和架构图采用 [MIT 许可证](LICENSE)（[中文参考译文](LICENSE.zh-CN.md)）。授权范围不包括原始或处理后的 MRI 数据、定性图中的医学图像像素、课程材料、基于外部数据生成的模型输出，以及第三方依赖。完整的授权范围及排除项见[来源与排除项](NOTICE.zh-CN.md)。

如使用本研究代码，请引用本仓库及上文列出的源数据集论文。仓库引用信息见 [CITATION.cff](CITATION.cff)。

其他文档包括[贡献指南](CONTRIBUTING.zh-CN.md)、[行为准则](CODE_OF_CONDUCT.zh-CN.md)和[安全政策](SECURITY.zh-CN.md)。
