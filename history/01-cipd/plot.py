"""Plot the archived F1 comparisons. Robustness levels use a different metric."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    root = Path(__file__).resolve().parent
    data = json.loads((root / "results/metrics.json").read_text(encoding="utf-8"))
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((n for n in ("SimSun", "Songti SC", "Noto Serif CJK SC") if n in fonts), None)
    en = "Times New Roman" if "Times New Roman" in fonts else "DejaVu Serif"
    plt.rcParams.update({"font.family": [en, zh] if zh else [en], "font.size": 10})
    names = ["规则", "词级 TF-IDF", "朴素贝叶斯", "字符 TF-IDF", "BGE 句向量"] if zh else [
        "Rules", "Word TF-IDF", "Naive Bayes", "Character TF-IDF", "BGE embedding"]
    series = ["M1_规则", "M2_TF-IDF词级", "M2b_朴素贝叶斯", "M3_字符ngram", "M4_语义bge"]
    first = [data["main"][k]["f1"] for k in series]
    second = [data["lofo_avg"][k] for k in series]
    fig, ax = plt.subplots(figsize=(7.0, 3.35))
    labels = ("原测试集", "六轮留一类别均值") if zh else ("Original test", "Mean of six held-out families")
    for i, (scores, color, offset) in enumerate(((first, "#124C66", .18), (second, "#A33C2A", -.18))):
        bars = ax.barh([4 - j + offset for j in range(5)], scores, height=.30,
                       color=color, label=labels[i])
        ax.bar_label(bars, labels=[f"{x:.3f}" for x in scores], padding=4, fontsize=9)
    ax.set_yticks(list(range(5)), labels=names[::-1])
    ax.set_xlim(0, 1.13)
    ax.set_xticks([0, .2, .4, .6, .8, 1])
    ax.set_xlabel("注入类 F1" if zh else "F1 for injection messages")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E4E9EC", linewidth=.6)
    ax.legend(loc="lower center", bbox_to_anchor=(.48, .99), ncol=2, frameon=False)
    fig.tight_layout(pad=.45)
    fig.savefig(root / "results/f1.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
