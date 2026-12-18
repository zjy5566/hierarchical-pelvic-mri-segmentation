# 贡献指南

[English](CONTRIBUTING.md) · [中文首页](README.zh-CN.md)

感谢你参与改进这个研究代码仓库。欢迎提交缺陷修复、文档更正、测试和小范围的可复现性改进。涉及较大改动时，请先通过 Issue 讨论，再提交 Pull Request。

## 配置开发环境

请在虚拟环境中使用 Python 3.10–3.12。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest
```

Pull Request 应确保不依赖数据集的测试通过。修正程序行为时，请添加针对性测试，避免引入无关的格式或架构改动。

## 医学数据安全

请勿提交或附加 NIfTI 体积数据、患者信息、含身份标识的截图、用受限数据训练的模型检查点或访问凭据。测试和缺陷报告请使用合成数组或合成 NIfTI 文件。引用官方数据集时请使用 DOI，避免通过本仓库再分发数据。

## 提交 Pull Request

请在描述中说明以下信息。

1. 遇到的问题和预期行为。
2. 所采用的实现方案。
3. 执行过的测试。
4. 改动是否影响数据处理、评估指标或已保存的检查点。

提交独立创作的代码，即表示你同意按本仓库的 [MIT 许可证](LICENSE)分发该代码。只有在第三方代码或素材的出处和兼容许可均有明确记录时，才能将其提交。

## 提交缺陷报告

报告可复现的问题时，请说明执行的命令、预期结果和实际结果，并注明 Python、操作系统、PyTorch、运行设备和 CUDA 版本。请尽量提供无需数据或仅使用合成数据的最小复现示例，确认报告中没有患者信息或受限数据集内容。安全问题和患者隐私问题请通过[安全政策](SECURITY.zh-CN.md)中所列的私密渠道报告。
