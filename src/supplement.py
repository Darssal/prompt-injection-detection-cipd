"""复核 CIPD-Chat 重复计数的影响。运行 python src/supplement.py。"""
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results"
keys = ("char", "sem", "mix")
freq, groups = Counter(), {}
# 只合并原文完全相同的记录，保留大小写、空白和标点。
for line in (out / "cipd.jsonl").read_text("utf8").splitlines():
    row = json.loads(line)
    text = row["text"]
    pred = tuple(int(row["scores"][k] >= 0.50) for k in keys)
    pair = row["label"], pred
    if groups.setdefault(text, pair) != pair or pred[2] != row["pred"]:
        raise ValueError("同文标签或预测不一致，停止合并")
    freq[text] += 1

print("原文出现次数及对应组数", sorted(Counter(freq.values()).items()))
# 两组实验使用相同判定，只改变每组原文的计数权重。
for mode in ("按记录", "按原文"):
    weights = freq if mode == "按记录" else dict.fromkeys(groups, 1)
    pos = sum(weights[t] * y for t, (y, _) in groups.items())
    print(mode, "总数", sum(weights.values()), "正例", pos)
    f1 = {}
    for i, k in enumerate(keys):
        counts = Counter()
        for t, (y, pred) in groups.items():
            counts[y, pred[i]] += weights[t]
        tp, fp, fn = counts[1, 1], counts[0, 1], counts[1, 0]
        f1[k] = Fraction(2 * tp, 2 * tp + fp + fn)
        print(k, "TP FP FN", tp, fp, fn, "F1", f1[k], f"{float(f1[k]):.4f}")
    for k in ("char", "sem"):
        delta = f1["mix"] - f1[k]
        print("mix -", k, delta, f"{float(delta):+.4f}")
