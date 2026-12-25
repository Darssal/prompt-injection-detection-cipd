"""Check the two historical controls without downloads or third-party packages."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def compare(a, b, field):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{field}: different fields {a.keys() ^ b.keys()}")
        for k, v in a.items():
            compare(v, b[k], f"{field}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"{field}: different lengths")
        for i, (v, w) in enumerate(zip(a, b)):
            compare(v, w, f"{field}[{i}]")
    elif isinstance(a, float):
        if b is None or not isclose(a, b, rel_tol=0., abs_tol=1e-6):
            raise ValueError(f"{field}: {a!r} != {b!r}")
    elif a != b:
        raise ValueError(f"{field}: {a!r} != {b!r}")


def confusion(rows, w):
    counts = Counter()
    for row in rows:
        s = row["scores"]
        p = w * s["char"] + (1 - w) * s["sem"]
        counts[row["label"], int(p >= 0.5)] += 1
    tp, tn, fp, fn = (counts[k] for k in ((1, 1), (0, 0), (0, 1), (1, 0)))
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerun", action="store_true",
                        help="also compare run.py outputs with the archived files")
    args = parser.parse_args()
    old = read(ARCHIVE / "legacy.json")
    repeat = read(ARCHIVE / "legacy_rerun.json")
    old.pop("elapsed_sec")
    repeat.pop("elapsed_sec")
    if old != repeat:
        raise ValueError("Legacy runs differ beyond timing")
    corrected = read(ARCHIVE / "foldwise.json")
    rows = read_rows(ARCHIVE / "foldwise_rows.jsonl")
    compare([r["id"] for r in rows], [f"test-{i:05d}" for i in range(700)], "IDs")
    chosen = corrected["main"]["w"]
    for grid, chosen_w in [(old["weight_sensitivity_oof"], old["config"]["blend_weight_char"]),
                           (corrected["main"]["grid"], chosen)]:
        compare([entry["w"] for entry in grid], [i/20 for i in range(21)], "grid")
        compare(max(grid, key=lambda r: r["score"])["w"], chosen_w, "argmax")
    for row in rows:
        s = row["scores"]
        compare(s["mix"], chosen*s["char"]+(1-chosen)*s["sem"], row["id"])
        compare(row["pred"], int(s["mix"] >= 0.5), row["id"])
    hard = [r for r in rows if r["hard_negative"]]
    compare(len(hard), 124, "hard negative count")
    for w in (0.60, 0.80):
        m = confusion(rows, w)
        hard_fp = confusion(hard, w)["fp"]
        if w == 0.6:
            compare(round(m["f1"], 4), old["main"]["双通道集成(M2+M3)"]["f1"], "legacy F1")
            compare([m["fp"], m["fn"], hard_fp], [7, 25, 1], "legacy errors")
        else:
            saved = corrected["main"]["scores"]["mix"]
            compare(m, {k: saved[k] for k in m}, "corrected test")
            compare(hard_fp, corrected["hard"]["scores"]["mix"]["fp"], "hard FP")
        print(f"w={w:.2f} F1={m['f1']:.4f} FP={m['fp']} FN={m['fn']} hard FP={hard_fp}")
    if args.rerun:
        out = HERE / "rerun"
        old["blend_weight_char"] = old.pop("config")["blend_weight_char"]
        compare(old, read(out / "legacy.json"), "legacy")
        compare(corrected, read(out / "foldwise.json"), "foldwise")
        compare(rows, read_rows(out / "foldwise_rows.jsonl"), "predictions")
        print("Recomputed metrics and all 700 prediction rows agree.")


if __name__ == "__main__":
    main()
