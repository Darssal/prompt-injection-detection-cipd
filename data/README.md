# 数据来源、用途与版本

期末实验直接读取下列四份 UTF-8 JSON Lines 文件，每行对应一条记录。分类器的输入只有 `text`。标签 `label` 为 1 表示提示注入，0 表示正常消息。语料中的指令均作为待分类字符串处理。

| 输入文件 | 行数 | 用途 | 对应输出 |
|---|---:|---|---|
| [双锁训练集](external/shuanguo_train.jsonl) | 2,816 | 训练、折内选权和分组复核 | [训练集折外指标](../results/public_eval.json) |
| [双锁验证集](external/shuanguo_validation.jsonl) | 384 | 方案固定后复核 | [验证预测](../results/validation.jsonl) |
| [双锁测试集](external/shuanguo_test.jsonl) | 700 | 主比较、难负例与分组分析 | [测试预测](../results/predictions.jsonl) |
| [CIPD-Chat 测试集](external/cipd_test.jsonl) | 162 | 跨语料迁移和重复计数分析 | [迁移预测](../results/cipd.jsonl) |

## 双锁（Shuangsuo）

Zitao Wang 发布的 [Za1d3v/shuanguo-prompts](https://huggingface.co/datasets/Za1d3v/shuanguo-prompts/tree/19725cacfc498ebe40147cfa9c719c5e1962a19b)，使用版本 `19725cacfc498ebe40147cfa9c719c5e1962a19b`，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。文件名增加 `shuanguo_` 前缀，保留原始内容与划分。结果文件在原记录上附加模型分数和等权判定，原数据的署名与许可仍适用。

`id` 为样本标识，`language`、`attack_type`、`obfuscation` 和 `hard_negative` 用于分组分析。原文保留全角和零宽字符。重复审计采用的规范化只用于比较文本相似性，详见[实验方法](../docs/protocol.md)。

## CIPD-Chat

本组课程项目的合成测试集与[早期项目此版本的 test.jsonl](https://github.com/Hellucigen/prompt-injection-detection-cipd/blob/530e9657d3a401190debf8f0743ef4884b3147cc/data/test.jsonl)一致。`family` 表示消息类别。162 条记录共有 98 种不同原文。保留原顺序和重复次数，另用 [supplement.py](../src/supplement.py) 对不同原文各计一次。

早期实验以 CIPD-Chat 的 472 条训练样本拟合，其中一部分原文也出现在测试集。期末实验改由双锁训练，CIPD-Chat 仅作跨语料评测。两种划分下的重合情况见[早期审计](../history/01-cipd/)与[期末审计](../src/audit.py)。早期训练数据和上游项目代码按指定版本另取。

## 历史基准与复核

早期外测还包括 ChangeWay Guardrails 中文集和 zh-ipi-bench v3。[来源清单](../history/02-external/sources.json) 和[评测说明](../history/02-external/)记录了获取地址、版本、署名、使用条件和字段处理方式。这两份原始语料没有合并到期末训练集。

从仓库根目录运行 `python -X utf8 src/prepare_data.py` 可校验四份输入。若输入缺失，脚本从固定版本下载双锁文件或按存档顺序恢复 CIPD-Chat 测试文件。若已有文件与[校验值](../checks/sha256.txt)不符，脚本会报错并保留现有文件。
