# 01　CIPD-Chat 早期基线与重复文本审计

这项实验用中文合成对话训练模型，比较常规分类、留一类攻击评测（LOFO）和字符形式变化下的表现。**早期测试集有 72 条记录与同阶段训练集的原文完全相同。** 因此，常规测试中的满分只能描述这批记录的表现。期末主实验改用双锁训练和测试，CIPD-Chat 仅用于额外的跨语料评测。

## 数据和版本

上游为 [Hellucigen/prompt-injection-detection-cipd 的固定提交](https://github.com/Hellucigen/prompt-injection-detection-cipd/tree/530e9657d3a401190debf8f0743ef4884b3147cc)。[构建脚本](https://github.com/Hellucigen/prompt-injection-detection-cipd/blob/530e9657d3a401190debf8f0743ef4884b3147cc/src/build_dataset.py) 记录了模板、场景和类别的生成过程，元数据记录的种子为 20261118。复核直接读取该提交提供的数据，以文件实际行数和标签为准。上游没有标明开源许可，本目录提供来源、校验清单、本组运行结果及复现入口，不重复分发其代码与原文。

| 划分 | 注入 | 正常 | 记录数 | 不同原文数 | 其中也在训练集中的记录数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 192 | 280 | 472 | 289 | — |
| 测试 | 66 | 96 | 162 | 98 | 72 |
| 字符变化评测 | 280 | 160 | 440 | 424 | 22 |

[文本审计](results/audit.json) 直接比较原始 `text` 字段，保留标点、空格和大小写。在测试集的 72 条重合记录中，21 条为注入、51 条为正常，对应 33 种不同原文。期末对 162 条记录去重至 98 条的统计针对测试集内部重复，与这里的跨划分重合分开计算。

## 评测过程

1. 使用原有的 [分类器](https://github.com/Hellucigen/prompt-injection-detection-cipd/blob/530e9657d3a401190debf8f0743ef4884b3147cc/src/methods.py) 和 [评测入口](https://github.com/Hellucigen/prompt-injection-detection-cipd/blob/530e9657d3a401190debf8f0743ef4884b3147cc/src/evaluate.py) 运行 `--fast`。主测试包括规则、词级 TF-IDF、朴素贝叶斯、字符 TF-IDF、BGE 句向量与格式异常六项。词级方法使用 scikit-learn 默认分词规则，没有单独做中文分词。字符与语义分数在这个阶段独立报告。
2. LOFO 每轮从训练集移除一类注入，再用该类测试注入和相同的 96 条正常消息计算 F1。对六轮结果取算术平均。格式异常方法未进入 LOFO。上游另存的 `family_f1` 只用了各类正例，不能替代包含正常对照的 LOFO。
3. 字符变化评测中，原始组的 40 条注入和 80 条正常消息一起计算 F1。其余四组每组有 60 条注入和 20 条正常，原始程序只取正例，故 `decay` 里的这四项均是召回率，不能直接与原始组 F1 求差。

![同一语料常规测试与六轮留一类别对照](results/f1.png)

| 方法 | 常规 F1 | 六轮 LOFO 平均 F1 | 装饰召回率 | 同音召回率 | 拆字召回率 | 混合召回率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 规则 | 0.4471 | 0.479 | 0.017 | 0.050 | 0.050 | 0.000 |
| 词级 TF-IDF | 0.9524 | 0.680 | 0.517 | 0.733 | 0.883 | 0.867 |
| 朴素贝叶斯 | 0.9524 | 0.683 | 0.517 | 0.733 | 0.883 | 0.867 |
| 字符 TF-IDF | 1.0000 | 0.917 | 1.000 | 0.983 | 1.000 | 1.000 |
| BGE 句向量 | 1.0000 | 0.952 | 0.983 | 0.683 | 1.000 | 0.950 |
| 格式异常 | 0.3297 | — | — | — | — | — |

[实测指标](results/metrics.json) 保留所有原始字段与本组复跑耗时。[比较记录](results/comparison.json) 按上游程序输出的数值精度逐字段对照，除受机器影响的耗时外，七个字段组均一致。

## 复现

在本目录运行下列命令。先准备上游固定版本，放到仓库之外。第一步只需要 Git 和 Python 3.11，程序会验证 [输入清单](inputs.json)、重新统计文本重合、核对已存指标。清单对文本统一 LF 换行后计算 SHA-256。

```sh
git clone https://github.com/Hellucigen/prompt-injection-detection-cipd.git ../../../cipd-original
git -C ../../../cipd-original checkout --detach 530e9657d3a401190debf8f0743ef4884b3147cc
python reproduce.py --upstream ../../../cipd-original
```

要重新训练，请在独立的 Python 3.11 环境中安装依赖。若本地已有相同版本的模型，可直接指定其上级模型目录，跳过下载。这里的 `../../../cipd-models` 下应有 `BAAI/bge-small-zh-v1.5/model.safetensors` 和相应的配置文件。

```sh
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5',revision='7999e1d3359715c523056ef9478215996d62a620',local_dir='../../../cipd-models/BAAI/bge-small-zh-v1.5',allow_patterns=['*.json','*.txt','model.safetensors'])"
python reproduce.py --upstream ../../../cipd-original --models ../../../cipd-models --run
python plot.py
```

可用环境变量 `CIPD_UPSTREAM` 和 `CIPD_MODELS` 替代两个路径参数。脚本先验证 [BGE 权重](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620)，再在临时目录中执行固定版本的离线 CPU 评测。默认只打印指标对照，不覆盖存档。可加 `--save` 和新的 JSON 文件名以另存本次结果。`plot.py` 根据存档重绘本页图表，未安装中文字体时采用英文标签。
