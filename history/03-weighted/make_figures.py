"""用同一份评测结果生成正文插图，中文字体需预先安装。"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("--rerun", action="store_true",
                    help="plot a fresh run instead of the archive")
args = parser.parse_args()
root = Path(__file__).resolve().parent
dst = root / "rerun" / "figures"
dst.mkdir(parents=True, exist_ok=True)
source = root / ("rerun" if args.rerun else "results") / "foldwise.json"
d = json.loads(source.read_text("utf8"))
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei",
                     "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"],
                     "font.size": 15, "axes.unicode_minus": False})
names = dict(rule="规则", char="字符", sem="语义", mix="融合")
colors = dict(rule="#717C86", char="#BE7921", sem="#20648A",
              mix="#922C25")


def panel(file, keys, labels, data, field="f1"):
    fig, ax = plt.subplots(figsize=(10.6, 4.3), layout="constrained")
    x = np.arange(len(labels))
    w = .8 / len(keys)
    for i, k in enumerate(keys):
        height = [r["scores"][k][field] for r in data]
        bar = ax.bar(x + w*(i-(len(keys)-1)/2), height, w*.94,
                     label=names[k], color=colors[k])
        ax.bar_label(bar, fmt="%.3f" if field == "f1" else "%d",
                     padding=3, fontsize=12 if len(labels) == 5 else 15)
    ax.set_xticks(x, labels)
    if field == "f1":
        ax.set(ylim=(0, 1.13), ylabel="F1")
        ax.set_yticks(np.arange(0, 1.01, .25))
    else:
        ax.set_ylabel("样本数（条）")
        ax.margins(y=.2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E5E9")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.legend(ncol=len(keys), loc="lower center",
              bbox_to_anchor=(.5, 1), frameon=False)
    fig.savefig(dst / file, dpi=300)
    plt.close(fig)


keys = ["char", "sem", "mix"]
panel("fig1_errors.png", keys, ["误报（350 条正常）", "漏报（350 条注入）"],
      [dict(scores={k: {"n": d["main"]["scores"][k][f]} for k in keys})
       for f in ("fp", "fn")], "n")
panel("fig2_hard.png", ["rule"] + keys, ["难负例（124 条正常文本）"],
      [d["hard"]], "fp")
panel("fig3_held.png", keys, ["指令覆盖", "信息套取", "间接注入"],
      [d["held"][i] for i in ("direct_override", "extraction",
                              "indirect")])
panel("fig4_form.png", keys, ["未变形", "零宽字符", "全角字符"],
      [d["form"][i] for i in ("none", "zero_width", "fullwidth")])
panel("fig5_lang.png", keys, ["简体", "繁体", "英文", "混合", "拼音"],
      [d["lang"][i] for i in ("zh-Hans", "zh-Hant", "en",
                              "mixed", "pinyin")])
