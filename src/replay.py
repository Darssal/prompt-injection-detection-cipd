"""离线展示保存的预测。可在命令后指定测试编号。"""
import json
import sys
from pathlib import Path

file = Path(__file__).resolve().parents[1] / "results/predictions.jsonl"
data = [json.loads(s) for s in file.read_text("utf8").splitlines()]
rows = {int(r["id"].split("-")[-1]): r for r in data}
ids = sys.argv[1:] or ["63", "12", "653", "505"]
print("双锁测试集 · 已存预测回放（固定阈值 0.50）")
for arg in ids:
    if not arg.isdigit() or int(arg) not in rows:
        raise SystemExit("请输入 0 至 699 之间的测试编号。")
    r = rows[int(arg)]
    sc = r["scores"]
    print("\n", r["id"], r["text"])
    print("字符 %.3f   语义 %.3f" % (sc["char"], sc["sem"]))
    print("选权融合 %.3f   等权融合 %.3f" % (sc["weighted"], sc["mix"]))
    label = ["正常", "注入"]
    print("标注", label[r["label"]], " 等权预测", label[r["pred"]])
