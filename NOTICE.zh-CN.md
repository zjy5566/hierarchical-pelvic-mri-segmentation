# 来源与排除项

[English](NOTICE.md) · [中文首页](README.zh-CN.md)

项目源于作者指定的 `cw2-pt(1)/cw2-pt` 文件夹中的 Python 源码。当前公开版本增加了稳健的数据配对和校验、确定性的实验控制、命令行选项、修正后的逐层评估、合成数据测试和项目元数据。原始源码的哈希保存在 `ORIGINAL_SOURCE_CHECKSUMS.sha256`，当前源码的哈希保存在 `SOURCE_CHECKSUMS.sha256`。发布内容不包含教学 PDF、原始医学图像体积、模型检查点、缓存、归档文件或 AppleDouble 文件。

项目使用公开的 **Male Pelvic MR Dataset 2**，其官方 Zenodo 记录标题为 **Cross-institution Male Pelvic Structures**。

- https://doi.org/10.5281/zenodo.7013610

记录介绍了来自七项研究的 589 个 T2 加权 MRI 体积及八种结构的人工标注。它要求注明 Li 等人的工作《Prototypical few-shot segmentation for cross-institution male pelvic structures with spatial registration》。

- https://doi.org/10.1016/j.media.2023.102935

数据可公开下载。英文原文记录，当前 Zenodo 条目的 Rights 部分未列出明确的数据集许可证。公开访问不意味着数据受本仓库的 MIT 许可证授权。本仓库不分发数据集文件。用户须查阅并遵守来源记录中适用的条款和署名要求。

以下由作者提供的图片用于项目文档。

- `assets/segmentation-comparison.jpg`
- `assets/hierarchical-unet-architecture.jpg`

分割对比图包含一张来自公开数据集的 MRI 切片，叠加了 L3 层级的人工标注和模型预测。[首页](README.zh-CN.md)在该图旁列出了数据集及相关论文的 DOI。架构图是作者独立绘制的共享 U-Net 及其三个输出层级示意图。两张图均从透明 PNG 原图导出到白色背景，以便其中的黑色标签在 GitHub 的亮色和暗色主题下都清晰可读，除此之外没有更改科研内容。两张图中都没有可见的姓名、学号、患者标识符或病例标识符。

这些图片分别记录了项目方法和一个定性示例。架构图受 MIT 许可证授权。分割对比图中的医学图像像素仍受来源数据集适用条款约束。展示这张图不意味着底层 MRI 或数据集采用 MIT 许可证，也不意味着这张图可以用作医学数据集。

## 作者声明

学生自行撰写的代码和绘制的架构图由仓库所有者独立完成，作者仅为仓库所有者。本声明不主张拥有医学数据、医学图像像素、课程材料、外部依赖或其他外部权利人所拥有材料的权利。

NumPy、PyTorch、NiBabel、SciPy、Matplotlib 和 tqdm 均为外部依赖，仓库未内置其源码，各依赖仍遵循各自的许可证。

## 许可证适用范围

`LICENSE` 中的 [MIT 许可证](LICENSE)适用于独立创作的代码和项目材料，包括以下内容。

- `data.py`
- `model.py`
- `run.py`
- `test.py`
- `utils.py`
- `tests/`
- `.github/`
- 非图片项目文档和元数据
- `assets/hierarchical-unet-architecture.jpg`

该许可证不适用于原始或处理后的 MRI 数据、`assets/segmentation-comparison.jpg` 中的医学图像像素、课程或考核材料、基于外部数据生成的模型检查点或输出、第三方依赖，以及其他权利归外部所有的材料。定性示例图用于公开项目文档，已标注来源。本仓库不授予底层 MRI 的额外复用权利。
