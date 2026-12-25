# 早期外部评测与同域训练对照

这一阶段检验在 CIPD-Chat 上训练的分类器能否迁移到其他语料。训练集来自 [CIPD-Chat 早期版本](https://github.com/Hellucigen/prompt-injection-detection-cipd/tree/530e9657d3a401190debf8f0743ef4884b3147cc)，共 472 条，其中注入 192 条、正常 280 条。下表按注入类计算 F1，报警阈值固定为 0.50。外部测试标签仅用于计分。

| 评测范围 | 注入 / 正常 | 字符 M3 | 语义 M4 | 取两路较高分 |
|---|---:|---:|---:|---:|
| CIPD-Chat 原测试集 | 66 / 96 | 1.0000 | 1.0000 | 1.0000 |
| 双锁简体中文 | 104 / 95 | 0.8783 | 0.8696 | 0.8930 |
| ChangeWay 中文 | 2,665 / 4,443 | 0.7789 | 0.5949 | 0.7694 |
| zh-ipi-bench v3 中文 | 1,323 / 61 | 0.9787 | 0.9628 | 0.9784 |
| 双锁全部语言 | 350 / 350 | 0.7684 | 0.7756 | 0.7848 |
| zh-ipi-bench v3 全部语言 | 1,478 / 78 | 0.9753 | 0.9611 | 0.9751 |

双锁和 zh-ipi-bench 的中文子集包含在各自的全语言结果里，六行样本数不能相加。早期融合按 `max(M3, M4)` 判定，任一路达到阈值就报警。期末主实验改用双锁训练和等权平均，详见[项目主页](../../README.md)。

## 怎样解读这些结果

- **重复样本。** CIPD-Chat 的 162 条原始测试记录中，72 条与早期训练原文完全相同。剔除这 72 条后剩 90 条，再按原文和标签去重剩 65 条。ChangeWay 中文原有 7,108 条，相同原文和标签只计一次后剩 7,077 条。三个补充视图连同上表六个视图均保存在 [external_metrics.json](results/external_metrics.json)。期末评测用双锁训练，CIPD-Chat 的 162 条测试记录按原文去重后为 98 条。两次统计的训练集与排除条件不同。
- **同域对照。** [shuangsuo_control.py](shuangsuo_control.py) 保持双锁简体测试集 199 条不变，改用双锁简体训练集 847 条。语义模型 F1 从 0.8696 升至 0.9671。按 CIPD-Chat 的训练规模和类别数抽取 472 条双锁消息，语义模型 F1 为 0.9626。该次抽样使用种子 20261118，所选编号见 [shuangsuo_control.json](results/shuangsuo_control.json)。单次匹配抽样无法衡量不同抽样的波动。
- **类别比例。** zh-ipi-bench 中文组只有 61 条正常样本。阅读 F1 时应一并查看误报率、召回率和平衡准确率。图中“阡陌”对应 ChangeWay Guardrails，结果文件中记作 `qianmo`。

![早期中文外测的注入检出率、误报率与平衡准确率](results/external_effectiveness.png)

## 离线核对

在本目录执行 `python -B verify.py`，只需 Python 标准库。程序用 [predictions.csv](results/predictions.csv) 的 9,526 行匿名编号、标签及分数重算表中六组的混淆矩阵和 F1，并检查同域对照的汇总计数。该文件不含消息原文。按原文判断重合和去重需重新获取数据。

记录包含六种检测方法、取最高分的融合及始终报正类的对照。M1 为规则，M2 为词级 TF-IDF，M2b 为朴素贝叶斯，M3 为字符 n-gram，M4 为 BGE 句向量，M5 为格式异常。详见 [external_metrics.csv](results/external_metrics.csv)。

## 复现实验

使用 Python 3.11，在本目录新建并激活独立环境。先获取固定提交的早期项目，指定 `CIPD_UPSTREAM` 指向其根目录。已经按 [01-cipd](../01-cipd/README.md) 准备好的本地副本可直接复用。

```sh
git clone --no-checkout https://github.com/Hellucigen/prompt-injection-detection-cipd.git .cache/upstream
git -C .cache/upstream checkout --detach 530e9657d3a401190debf8f0743ef4884b3147cc
python -m pip install -r requirements.txt
```

在 PowerShell 中执行

```powershell
$env:CIPD_UPSTREAM = (Resolve-Path ".cache/upstream").Path
python -B -X utf8 run_all.py
```

在 Linux 或 macOS 的 shell 中执行

```sh
export CIPD_UPSTREAM="$PWD/.cache/upstream"
python -B -X utf8 run_all.py
```

1. `paths.py` 检查上游源码、两份语料和指标文件的内容指纹，兼容 LF 与 CRLF。历史指标中的 `train_sha256` 记录原文件字节，检出时的换行差异可能改变该值。
2. `prepare_inputs.py` 从原发布地址取得外部测试文件和固定版本 BGE 权重，逐一校验并缓存在 `.cache/`。可通过 `CIPD_EXTERNAL_CACHE` 指定已有的缓存根目录，其子目录为 `inputs/` 与 `models/`。
3. `evaluate_external.py` 复用上游分类器在 CPU 上拟合，按任务字段读取外测消息。相同文本只推断一次，再按原始顺序与频次还原分数。`shuangsuo_control.py` 另取双锁训练集并计算同域对照。
4. `plot_results.py` 和 `verify.py reproduced` 完成绘图与核对。绘图需中文字体。全部新输出进入 `reproduced/`，保留 `results/` 内的历史输出。

[来源清单](sources.json) 记录原始版本、下载地址与文件指纹。双锁和 zh-ipi-bench 来源记录标明 CC BY 4.0，ChangeWay Guardrails 标明 CC BY-NC-SA 4.0。请按各自发布方的使用条件取得数据。本目录不分发原始语料、上游项目源码或模型权重。
