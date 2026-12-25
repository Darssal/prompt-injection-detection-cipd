# 实验设备与运行环境

设备信息来自期末提交前复核和发布前重跑所在的本机。硬件通过 Windows CIM 与 nvidia-smi 查询，依赖版本读取自实验虚拟环境。历史阶段的参数以各自目录记录为准，未留存的机器配置不作推断。

**主实验实际在 CPU 上运行。** 语义编码器在 `src/evaluate_public.py` 中明确指定 `device="cpu"`。字符特征和逻辑回归使用 scikit-learn。机器有独立显卡，PyTorch 也带 CUDA 支持，但本轮没有用 GPU 训练或推理。

| 硬件 | 本机配置 |
|---|---|
| 主机厂商 | Acer |
| 处理器 | Intel Core i5-13500HX（第 13 代），14 核、20 线程 |
| 内存 | 16 GiB，2 × 8 GiB DDR5-4800 |
| 实验所在磁盘 | 2 TB NVMe SSD（标称容量） |
| 集成显卡 | Intel UHD Graphics |
| 独立显卡 | NVIDIA GeForce RTX 4060 Laptop GPU，驱动报告可见显存 8,188 MiB |
| NVIDIA 驱动 | 581.15 |

| 软件 | 复核时读取的版本 |
|---|---|
| 操作系统 | Windows 11 专业版 64 位，10.0.26200 |
| Python | CPython 3.11.0，AMD64 |
| PyTorch | 2.5.1+cu121 |
| Sentence Transformers / Transformers | 5.2.2 / 5.1.0 |
| scikit-learn / NumPy / SciPy | 1.8.0 / 2.4.0 / 1.16.3 |
| Matplotlib / Pillow | 3.10.8 / 12.0.0 |

完整记录见 [environment.json](../checks/environment.json)，主要安装依赖见 [requirements.txt](../requirements.txt)。依赖文件采用跨平台发布号 `torch==2.5.1`，实际安装的构建号单独记录。无需准备显卡。重绘中文图表需安装微软雅黑、黑体或 Noto Sans CJK SC 等中文字体。

## 训练与评测设置

- 编码器为 [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620)，版本锁定至 `7999e1d3359715c523056ef9478215996d62a620`。使用预训练参数，按划分分别编码，每批 64 条，取 512 维 CLS 向量并做 L2 归一化。
- 复核用 `model.safetensors` 的 SHA-256 为 `354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026`。指定 `BGE_PATH` 时由本地路径提供权重，请确认模型内容和版本。模型文件不随仓库发布。
- 字符特征用 `char_wb`、1–3 元、`min_df=2`、`sublinear_tf=True`。两路分别拟合逻辑回归，`solver=lbfgs`、`C=2`、`class_weight=balanced`，最大迭代次数 2,000，无手动学习率。
- 本机完整训练集拟合的两路 `n_iter_` 均为 17。此数字是实测优化器迭代次数，不代表交叉验证各折，也不表示对 BGE 训练了 17 轮。[拟合记录](../checks/fit.json)依次对应字符和语义分类器，包含训练矩阵尺寸、截距、样本 00012 的分数及与 700 条已存分数的最大绝对差。
- 随机种子为 20261118，训练集内分层五折，主阈值为 0.50，配对重采样每种 5,000 次。

## 线程与复核条件

复现入口会在启动子进程之前设置以下变量。本机使用本地模型离线复核，首次联网准备模型时不需要设置离线模式。

```text
PYTHONHASHSEED=0
OMP_NUM_THREADS=4
MKL_NUM_THREADS=4
OPENBLAS_NUM_THREADS=1
HF_HUB_OFFLINE=1
HF_HUB_DISABLE_TELEMETRY=1
```

同机对照检查了四份输出的完整字节及每条预测。切换系统或线性代数库后，浮点末位、优化器停止位置、图片字体或换行格式可能改变。复现工具分别报告文件一致性和数值差异。此处的硬件信息描述实际运行条件，没有据此测量线上吞吐量或请求延迟。
