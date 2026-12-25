"""Same-domain control: change only the training corpus and retain the 199 test rows."""
import json
import os
from collections import Counter
from random import Random

import evaluate_external as evaluation
from prepare_inputs import DATA, SOURCES, fetch
from paths import OUTPUT

PROJECT = evaluation.PROJECT


TRAIN_URL = ("https://huggingface.co/datasets/Za1d3v/shuanguo-prompts/resolve/"
             "19725cacfc498ebe40147cfa9c719c5e1962a19b/train.jsonl")
TRAIN_BLOB = "a7b47da05383bcbabdbeb31197d430a0b8f06958"


def main():
    train_file = DATA / "shuangsuo-train.jsonl"
    fetch((train_file, TRAIN_URL, TRAIN_BLOB))
    train = [r for r in evaluation.read_jsonl(train_file) if r["language"] == "zh-Hans"]
    test = [r for r in evaluation.read_jsonl(DATA / SOURCES["shuangsuo"]["file"])
            if r["language"] == "zh-Hans"]
    y = evaluation.np.array([r["label"] for r in test])
    texts = [r["text"] for r in test]
    scores, _, _ = evaluation.predict(train, texts)
    training_texts = {r["text"] for r in train}

    # Match both the number of examples and the label counts of the CIPD training set.
    rng = Random(20261118)
    counts = Counter(r["label"] for r in evaluation.read_jsonl(PROJECT / "data/train.jsonl"))
    matched_train = []
    for label in sorted(counts):
        matched_train.extend(rng.sample([r for r in train if r["label"] == label], counts[label]))
    rng.shuffle(matched_train)
    matched_scores, _, _ = evaluation.predict(matched_train, texts)
    report = {
        "train_url": TRAIN_URL, "train_blob": TRAIN_BLOB, "test_source": SOURCES["shuangsuo"],
        "train_filter": "zh-Hans", "test_filter": "zh-Hans",
        "threshold": evaluation.THRESHOLD, "n_train": len(train), "n_test": len(test),
        "n_train_positive": sum(r["label"] for r in train), "n_test_positive": int(y.sum()),
        "exact_overlap_rows": sum(t in training_texts for t in texts),
        "metrics": {m: evaluation.metrics(y, p) for m,p in scores.items()},
        "size_and_class_matched": {
            "seed": 20261118, "n_train": len(matched_train), "training_labels": dict(counts),
            "train_ids": [r["id"] for r in matched_train],
            "metrics": {m: evaluation.metrics(y, p) for m,p in matched_scores.items()},
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT / "shuangsuo_control.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, OUTPUT / "shuangsuo_control.json")
    print(f"Scored {len(test)} held-out rows with {len(train)} same-domain training rows.", flush=True)


if __name__ == "__main__":
    main()
