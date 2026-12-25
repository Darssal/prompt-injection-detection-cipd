"""只读本次保存的评测输出。图宽 14 cm，另存矢量版。"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
dst = root / "figures"
dst.mkdir(exist_ok=True)
d = json.loads((root / "results/public_eval.json").read_text("utf8"))
f = root / "results/predictions.jsonl"
rows = [json.loads(s) for s in f.read_text("utf8").splitlines()]
plt.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei", "SimHei"]
        if "Arial" in {f.name for f in matplotlib.font_manager.fontManager.ttflist}
        else ["DejaVu Sans", "Noto Sans CJK SC"],
    "font.size": 9, "axes.labelsize": 9, "axes.linewidth": .7,
    "axes.spines.right": False, "axes.spines.top": False,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "hatch.linewidth": .4,
    "axes.unicode_minus": False, "pdf.fonttype": 42})
keys = ["char", "sem", "mix"]
names = dict(char="字符", sem="语义", weighted="选权融合", mix="等权融合")
colors = ["#009988", "#0077BB", "#CC3311"]


def save(fig, file):
    for ext in (".png", ".pdf"):
        fig.savefig(dst / (file+ext), dpi=300, facecolor="white")
    plt.close(fig)


def panel(file, labels, title, ytitle, vals, legend, top, step,
          decimals=False, h=2.22):
    fig, ax = plt.subplots(figsize=(14/2.54, h), layout="constrained")
    x = np.arange(len(labels))
    w = .82 / len(legend)
    for i, v in enumerate(vals):
        loc = x + w * (i-(len(legend)-1)/2)
        bar = ax.bar(loc, v, .94*w, edgecolor="black", linewidth=.5,
                     color=colors[i], hatch=["//", "", ".."][i],
                     label=legend[i])
        ax.bar_label(bar, fmt="%.3f" if decimals else "%d",
                     fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=labels, xlabel=title, ylabel=ytitle,
           ylim=(0, top), yticks=np.arange(0, top+.001, step))
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.45, color="#ccd3db")
    ax.legend(ncol=len(legend), loc="lower center", frameon=False,
              bbox_to_anchor=(.5, 1), borderaxespad=.1)
    save(fig, file)


def changes(label, fixed):
    return sum(r["label"] == label and
               (r["pred"] == label) == fixed and
               (r["scores"]["sem"] >= .5) != r["pred"] for r in rows)


a = [[changes(lab, ok) for lab in (0, 1)] for ok in (True, False)]
top = 5 * (max(map(max, a))//5 + 2)
panel("fig1_changes", ["正常（350 条）", "注入（350 条）"],
      "真实标签", "判定改变的样本数（条）", a,
      ["等权纠正语义的错误", "等权新增的错误"], top, 5)
seq = ["char", "sem", "weighted", "mix"]
v = [[d["hard"]["scores"][k]["fp"] for k in seq]]
panel("fig2_hard", [names[k] for k in seq], "检测方法",
      "误报数（条）", v, ["难负例（124 条）"], 30, 5, h=2.02)
for file, source, codes, labels, title in [
    ("fig3_held", "held", ["direct_override", "extraction", "indirect"],
     ["指令覆盖", "信息套取", "间接注入"], "从监督训练中移除的攻击类别"),
    ("fig4_form", "form", ["none", "zero_width", "fullwidth"],
     ["未变形", "零宽字符", "全角字符"], "消息的字符形式")]:
    v = [[d[source][c]["scores"][k]["f1"] for c in codes] for k in keys]
    panel(file, labels, title, "F1", v, [names[k] for k in keys],
          1.16, .25, True)

lang = ["zh-Hans", "zh-Hant", "en", "mixed", "pinyin"]
z = np.array([[d["lang"][c]["scores"][k]["f1"] for c in lang]
              for k in keys])
fig, ax = plt.subplots(figsize=(14/2.54, 1.82), layout="constrained")
heat = ax.imshow(z, aspect="auto", cmap="cividis", vmin=0, vmax=1)
ax.set(xticks=range(5), xticklabels=["简体", "繁体", "英文", "混合", "拼音"],
       yticks=range(3), yticklabels=[names[k] for k in keys],
       xlabel="消息语言", ylabel="检测方法")
for (i, j), value in np.ndenumerate(z):
    ax.text(j, i, f"{value:.3f}", ha="center", va="center",
            fontsize=8.5, color="white" if value < .5 else "black")
fig.colorbar(heat, ax=ax, label="F1", ticks=[0, .5, 1], pad=.02)
save(fig, "fig5_lang")

