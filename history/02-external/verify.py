"""Verify archived predictions and aggregate data offline with the Python standard library."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", choices=("results", "reproduced"), nargs="?", default="results")
    path = Path(__file__).resolve().parent / parser.parse_args().folder
    report = json.loads((path / "external_metrics.json").read_text(encoding="utf-8"))
    stats = report["datasets"]
    control = json.loads((path / "shuangsuo_control.json").read_text(encoding="utf-8"))
    with (path / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {"cipd": 162, "shuangsuo": 700, "qianmo": 7108, "zhipi": 1556}
    check(Counter(r["dataset"] for r in rows) == expected, "unexpected prediction counts")
    methods = tuple(stats["cipd"]["metrics"])
    check(len(methods) == 8 and report["protocol"]["threshold"] == .5, "unexpected protocol")
    seq = Counter()
    for row in rows:
        ds = row["dataset"]
        seq[ds] += 1
        check(seq[ds] == int(row["source_row_1based"]), f"row order: {ds}")
        check(row["gold"] in ("0", "1"), "invalid label")
        check(all(0 <= float(row[m]) <= 1 for m in methods), "invalid score")
        check(float(row["M3_or_M4"]) == max(float(row["M3"]), float(row["M4"])), "fusion mismatch")
    groups = {
        "cipd": ("cipd", None),
        "shuangsuo_zh_hans": ("shuangsuo", "zh-Hans"),
        "qianmo_zh": ("qianmo", None),
        "zhipi_v3_zh": ("zhipi", "zh"),
        "shuangsuo_all_languages": ("shuangsuo", None),
        "zhipi_v3_all_languages": ("zhipi", None),
    }
    for name, (source, language) in groups.items():
        subset = [r for r in rows if r["dataset"] == source and (not language or r["language"] == language)]
        info = stats[name]
        check(len(subset) == info["n"], f"group size: {name}")
        for m in methods:
            counts = Counter((int(r["gold"]), int(float(r[m]) >= .5)) for r in subset)
            tp, fp, fn, tn = [counts[k] for k in [(1, 1), (0, 1), (1, 0), (0, 0)]]
            metric = info["metrics"][m]
            check([tp, fp, fn, tn] == [metric[k] for k in ("tp", "fp", "fn", "tn")], f"{name}/{m} counts")
            check(math.isclose(2 * tp / max(1, 2 * tp + fp + fn), metric["f1"], abs_tol=1e-12),
                  f"{name}/{m} F1")
        print(f"{name:28} n={len(subset):4}  max(M3,M4) F1={info['metrics']['M3_or_M4']['f1']:.4f}")
    matched = control["size_and_class_matched"]
    check(len(set(matched["train_ids"])) == matched["n_train"] == 472, "matched subset")
    check(matched["training_labels"] == report["protocol"]["training_labels"], "label distribution")
    for item in (control, matched):
        for m in methods:
            q = item["metrics"][m]
            check(sum(q[k] for k in ("tp", "fp", "fn", "tn")) == control["n_test"] == 199, m)
            check(q["tp"] + q["fn"] == control["n_test_positive"] == 104, m)
            check(math.isclose(2 * q["tp"] / (2 * q["tp"] + q["fp"] + q["fn"]), q["f1"]), m)
    print(f"Verified {len(rows)} rows, {len(groups)} views, {len(methods)} methods and control summaries.")


if __name__ == "__main__":
    main()
