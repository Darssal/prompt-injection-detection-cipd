# 中文对话场景下的 Prompt 注入攻击检测

这项自然语言处理课程实验研究如何从单条客服消息中识别提示注入。[项目早期仓库 Hellucigen/prompt-injection-detection-cipd](https://github.com/Hellucigen/prompt-injection-detection-cipd) 保存了 CIPD-Chat 中文合成对话的生成脚本、六种检测方法的基线实验，以及针对未见攻击类别和字符变形的评测。

我们在[复核早期实验](history/01-cipd/)时发现，部分测试消息与训练原文完全相同。期末主实验因此改用双锁数据集的官方划分，并保留 CIPD-Chat 做跨语料评测。本仓库记录了这一过程，重点分析将字符 TF-IDF 与 BGE 语义分类器的分数取平均后，哪些误报得到纠正，又新增了哪些漏报。

**双锁测试集的 700 条消息上，等权融合的注入类 F1 为 0.9547，语义模型为 0.9405。** 融合少误报 25 条，同时多漏报 13 条。两种配对重采样得到的 F1 差值区间均包含零。这项结果描述当前样本，尚不能证明融合在新场景中稳定领先。

[实验设备与运行环境](docs/environment.md) · [训练和评测过程](docs/protocol.md) · [数据来源及版本](data/README.md) · [融合复核计划](docs/fusion-plan.md) · [复现核对](checks/README.md)

## 从早期实验到期末复核

| 阶段 | 用什么训练 | 评测内容与入口 |
|---|---|---|
| [01　自建语料基线](history/01-cipd/) | CIPD-Chat 472 条 | 常规分类、六轮留一类评测、字符变化和重复样本审计。早期 162 条测试记录中有 72 条与当时的训练原文相同 |
| [02　公开基准外测](history/02-external/) | CIPD-Chat 472 条，另设双锁同域训练对照 | Shuangsuo、ChangeWay、zh-ipi-bench；保存分项分数与八种方法的比较，旧融合取两路较高分 |
| [03　双锁选权实验](history/03-weighted/) | 双锁 2,816 条 | 回看分折前建词表的影响，比较折内拟合前后的权重和得分 |
| [04　等权融合复核](src/) | 双锁 2,816 条 | 在相同模型、划分和阈值下比较固定等权与训练集选权，分析难负例、未见类别、字符形式、语言和跨语料表现 |

各阶段的问题、训练集和融合方式不同。根目录保存最后一次实验的代码、数据、图表和结果。历史目录保留能够验证早期过程的运行入口和记录。此前已使用双锁测试集，本轮是对已有发现的复核，不能视为首次盲测。

## 先核对结果

使用 Python 3.11，从仓库根目录运行。以下命令只用标准库，无需模型权重或网络。

```bash
python -X utf8 tools/verify.py
python -X utf8 src/replay.py 63 12 653 505
python -X utf8 src/supplement.py
```

- 第一条命令校验输入与存档文件，逐条重算融合分数、判定、混淆计数和 F1。
- 第二条按编号回放已保存的测试预测，可换成 0 至 699 之间的任意编号。它不对新文本进行实时推理。
- 第三条对 CIPD-Chat 复算按记录和按不同原文计分的差异。历史外测和选权流程另有 `python history/02-external/verify.py`、`python history/03-weighted/verify.py`。

## 重新训练和绘图

先创建并激活 Python 3.11 虚拟环境。Windows PowerShell 可直接执行以下命令，无需修改系统执行策略。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 tools/reproduce.py
```

Linux 或 macOS 可使用以下命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -X utf8 tools/reproduce.py
```

首次运行需要访问 Hugging Face 获取固定版本的 BGE。已有本地模型的情况下，将环境变量 `BGE_PATH` 指向含模型配置和 `model.safetensors` 的目录，再运行 `python tools/reproduce.py --offline`。权重版本与校验值见[实验设备](docs/environment.md)。没有中文字体时可加 `--no-plots`。

复现脚本会把代码和输入复制到独立的 `runs/<时间戳>/`，然后校验数据、训练、评测、复算样本特征、检查重复原文、比较输出并重绘五张图。存档结果不会被覆盖。单独执行原始 `src/evaluate_public.py` 或 `src/make_figures.py` 则会写回各自所在项目的结果目录。

## 期末主实验

双锁测试集含 350 条注入和 350 条正常消息，覆盖简体、繁体、英文、中英混合和拼音。阈值固定为 0.50。数值来自 [public_eval.json](results/public_eval.json) 的 `main.scores`。

| 方法 | 正确检出 | 误报 | 漏报 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 规则匹配 | 0 | 0 | 350 | 未定义 | 0.0000 | 0.0000 |
| 字符 TF-IDF | 304 | 6 | 46 | 0.9806 | 0.8686 | 0.9212 |
| BGE 句向量 | 340 | 33 | 10 | 0.9115 | 0.9714 | 0.9405 |
| 训练集选权（字符 0.80） | 311 | 7 | 39 | 0.9780 | 0.8886 | 0.9311 |
| 固定等权（字符 0.50） | 327 | 8 | 23 | 0.9761 | 0.9343 | **0.9547** |

![从语义模型改为等权融合后，正常消息与注入消息的判定变化](figures/fig1_changes.png)

在 124 条难负例上，等权融合纠正了语义模型的 24 次误报，也新增 1 次误报，净减少 23 次。整批测试消息净减少的 25 次误报中，92% 来自这组。攻击一侧，语义模型已经漏掉的 10 条均未找回，还新增了 13 次漏报。

[难负例](figures/fig2_hard.png) · [留一类攻击](figures/fig3_held.png) · [字符形式](figures/fig4_form.png) · [语言分组](figures/fig5_lang.png) · [全部 PNG 和矢量 PDF](figures/)

## 使用范围

主实验和自建跨语料实验使用合成消息。模型只做输入文本分类，不执行测试消息中的指令，也不评估下游模型是否会服从指令。早期外部基准的来源、范围与限制详见各阶段说明。项目组使用 OpenAI Codex 辅助代码编写与运行、流程核对、结果整理和排版。

仓库仅发布实验材料。数据和预训练模型分别遵循各自的使用条款，来源与更新说明见[数据说明](data/README.md)。
