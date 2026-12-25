"""Plot the two types of classification error and their balanced summary."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paths import OUTPUT


def main():
    data = json.loads((OUTPUT / "external_metrics.json").read_text(encoding="utf-8"))["datasets"]
    groups = ["shuangsuo_zh_hans", "qianmo_zh", "zhipi_v3_zh"]
    labels = ["双锁", "阡陌", "zh-ipi-bench"]
    methods = {"M1": "规则", "M2": "词级 TF-IDF", "M2b": "朴素贝叶斯",
               "M3": "字符 n-gram", "M4": "语义 BGE", "M5": "格式异常",
               "M3_or_M4": "字符或语义报警", "always_positive": "全部判为注入"}
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.5), facecolor="white")
    panels = [("recall", "注入检出率 ↑", "Blues"), ("fpr", "正常输入误报率 ↓", "Oranges"),
              ("balanced_accuracy", "平衡准确率 ↑", "BuGn")]
    for i, (ax, (key, title, cmap)) in enumerate(zip(axes, panels)):
        values = np.array([[data[g]["metrics"][m][key] for g in groups] for m in methods])
        ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_title(title, fontsize=14, pad=10)
        ax.set_xticks(range(3), labels=labels, fontsize=10)
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=5)
        ax.set_yticks(range(len(methods)), labels=list(methods.values()) if i == 0 else [""]*len(methods))
        for j in range(len(methods)):
            for k in range(3):
                value = values[j,k]
                color = "white" if value >= (0.69 if cmap == "Oranges" else 0.62) else "#17202b"
                ax.text(k, j, f"{value * 100:.1f}%", ha="center", va="center", color=color, fontsize=10.2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("CIPD-Chat 训练后的中文跨数据集表现", fontsize=19, fontweight="bold", y=0.985)
    fig.text(0.5, 0.052, "注入 / 正常样本数　　双锁 104 / 95　　 阡陌 2,665 / 4,443　　 zh-ipi-bench 1,323 / 61",
             ha="center", fontsize=10, color="#324456")
    fig.text(0.5, 0.014, "训练样本 472 条，固定阈值 0.5。平衡准确率给注入和正常两类相同权重。",
             ha="center", fontsize=9, color="#425466")
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.115, top=0.80, wspace=0.10)
    fig.savefig(OUTPUT / "external_effectiveness.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
