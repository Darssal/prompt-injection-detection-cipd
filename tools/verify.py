"""Check input provenance, saved scores and published metrics with Python's standard library."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math

ROOT = Path(__file__).resolve().parents[1]
FILES = ("predictions.jsonl", "validation.jsonl", "cipd.jsonl", "public_eval.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(a, b, name):
    if isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), f"{name}: fields differ")
        for k in a:
            compare(a[k], b[k], name + "." + k)
    elif isinstance(a, list) and isinstance(b, list):
        require(len(a) == len(b), f"{name}: different lengths")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{name}[{i}]")
    elif isinstance(a, float) and isinstance(b, (float, int)):
        require(math.isclose(a, b, abs_tol=1e-6, rel_tol=0), f"{name}: {a} vs {b}")
    else:
        require(a == b, f"{name}: values differ")


def read_jsonl(p):
    return [json.loads(r) for r in p.read_text(encoding="utf8").splitlines()]


def tally(rows, key, threshold):
    tp = fp = fn = tn = 0
    for row in rows:
        pos = row["scores"][key] >= threshold
        if row["label"]:
            if pos:
                tp += 1
            else:
                fn += 1
        elif pos:
            fp += 1
        else:
            tn += 1
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / (2 * tp + fp + fn),
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn),
                fpr=fp / (fp + tn))


def check_scores(rows, scores, title, threshold=0.50):
    for k, metrics in scores.items():
        observed = tally(rows, k, threshold)
        compare(observed, {v: metrics[v] for v in observed}, title + "." + k)
        if title == "test":
            print(f"{k:9} TP={observed['tp']:3} FP={observed['fp']:2} "
                  f"FN={observed['fn']:3} TN={observed['tn']:3} F1={observed['f1']:.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    run = p.parse_args().results
    base = ROOT / "results"
    for line in (ROOT / "checks" / "sha256.txt").read_text(encoding="utf8").splitlines():
        key, file = line.split("  ", 1)
        require(sha256((ROOT / file).read_bytes()).hexdigest() == key, file + ": checksum mismatch")
    print("Archived input/output checksums OK")
    summary = json.loads((run / FILES[-1]).read_text(encoding="utf8"))
    require(summary["threshold"] == .50 and summary["seed"] == 20261118, "configuration")
    grid = summary["main"]["grid"]
    require(len(grid) == 21, "candidate grid")
    w = max(grid, key=lambda x: x["f1"] - x["fpr"])["w"]
    require(w == summary["main"]["w"] == .80, "weight selection")
    for file, orig, split, size in zip(FILES[:3], ("shuanguo_test", "shuanguo_validation", "cipd_test"),
                                      ("test", "validation", "cipd"), (700, 384, 162), strict=True):
        raw = read_jsonl(ROOT / "data" / "external" / (orig + ".jsonl"))
        rows = read_jsonl(run / file)
        require(len(rows) == len(raw) == size, split + ": row count")
        for i, (x, y) in enumerate(zip(raw, rows)):
            require({k: y[k] for k in x} == x, f"{split}:{i} source mismatch")
            s = y["scores"]
            require(all(0 <= n <= 1 for n in s.values()), f"{split}:{i} score range")
            for name, coef in (("mix", .5), ("weighted", w)):
                val = coef * s["char"] + (1 - coef) * s["sem"]
                require(abs(s[name] - val) < 1e-12, f"{split}:{i} {name}")
            require(y["pred"] == int(s["mix"] >= .5), f"{split}:{i} prediction")
        check_scores(rows, summary["stress"][split]["scores"], split)
        if split == "test":
            check_scores(rows, summary["main"]["scores"], "main")
            for k, item in summary["sensitivity"].items():
                check_scores(rows, {k: item["scores"]}, "threshold", item["threshold"])
            for section, field in (("lang", "language"), ("form", "obfuscation")):
                for group, item in summary[section].items():
                    subset = [r for r in rows if r[field] == group]
                    require(len(subset) == item["n"], group)
                    check_scores(subset, item["scores"], group)
        print(split, len(rows), "records OK")
    if run.resolve() != base.resolve():
        for file in FILES:
            a, b = base / file, run / file
            if a.read_bytes() == b.read_bytes():
                print(file, "byte-identical")
            else:
                load = read_jsonl if file.endswith(".jsonl") else lambda f: json.loads(f.read_text("utf8"))
                compare(load(a), load(b), file)
                print(file, "equal within absolute tolerance 1e-6 (not byte-identical)")


if __name__ == "__main__":
    main()
