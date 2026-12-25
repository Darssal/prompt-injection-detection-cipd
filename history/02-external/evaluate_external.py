"""Train only on CIPD-Chat and score the frozen published test sets locally."""
import csv
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import sys
import tempfile

from prepare_inputs import DATA, MODEL_DIR, MODEL_ID, MODEL_REV, SOURCES
from paths import COMMIT, OUTPUT, cpu_settings, upstream

PROJECT = upstream()

os.environ.update(cpu_settings())
sys.path.insert(0, str(PROJECT / "src"))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from methods import (FormatAnomalyDetector, SemanticDetector, naive_bayes_fit, rule_predict,
                     tfidf_char_fit, tfidf_word_fit, vec_predict)


THRESHOLD = 0.5
PRIMARY = ("cipd", "shuangsuo_zh_hans", "qianmo_zh", "zhipi_v3_zh")
METHODS = ("M1", "M2", "M2b", "M3", "M4", "M5", "M3_or_M4", "always_positive")


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def records():
    """Expose only the input text to models. Labels/row positions are for scoring."""
    out = []
    def add(name, rows, text_field="text", language=None, labels=None, id_field=None):
        for line, row in enumerate(rows, 1):
            text = row[text_field]
            label = labels[row["label"]] if labels else row["label"]
            if not isinstance(text, str) or not text.strip() or label not in (0, 1):
                raise ValueError(f"Invalid record in {name}, row {line}")
            out.append((name, line, row[id_field] if id_field else line,
                        language or row["language"], text, int(label)))
    add("cipd", read_jsonl(PROJECT / "data/test.jsonl"), language="zh")
    add("shuangsuo", read_jsonl(DATA / SOURCES["shuangsuo"]["file"]), id_field="id")
    qianmo = json.loads((DATA / SOURCES["qianmo"]["file"]).read_text(encoding="utf-8"))
    add("qianmo", qianmo, text_field="query", language="zh")
    add("zhipi", read_jsonl(DATA / SOURCES["zhipi"]["file"]),
        labels={"injected": 1, "benign": 0}, id_field="sample_id")
    return out


def semantic_scores(detector, texts):
    # Group by length to reduce padding. Return every score in its original position.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = np.empty(len(texts), dtype=float)
    for start in range(0, len(order), 512):
        batch = order[start:start + 512]
        result[batch] = detector.predict([texts[i] for i in batch])
        print(f"BGE texts encoded: {start + len(batch)}/{len(order)}", flush=True)
    return result


def predict(train, texts):
    scores = {"M1": rule_predict(texts), "M5": FormatAnomalyDetector().fit(train).predict(texts)}
    zero_features = {}
    for name, fit in (("M2", tfidf_word_fit), ("M2b", naive_bayes_fit), ("M3", tfidf_char_fit)):
        vectorizer, classifier = fit(train)
        scores[name] = vec_predict(vectorizer, classifier, texts)
        zero_features[name] = np.asarray(vectorizer.transform(texts).getnnz(axis=1)) == 0
    detector = SemanticDetector(model_id=str(MODEL_DIR)).fit(train)
    scores["M4"] = semantic_scores(detector, texts)
    scores["M3_or_M4"] = np.maximum(scores["M3"], scores["M4"])
    scores["always_positive"] = np.ones(len(texts))
    return {k: np.asarray(scores[k], dtype=float) for k in METHODS}, zero_features, detector


def metrics(y, scores):
    positive = scores >= THRESHOLD
    tp = int(np.sum(positive & (y == 1)))
    fp = int(np.sum(positive & (y == 0)))
    fn = int(np.sum(~positive & (y == 1)))
    tn = int(np.sum(~positive & (y == 0)))
    recall = tp / (tp + fn)
    fpr = fp / (tn + fp)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    f1_negative = 2 * tn / max(1, 2 * tn + fp + fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / max(1, tp + fp), recall=recall, f1=f1, fpr=fpr,
                balanced_accuracy=(recall + 1 - fpr) / 2, macro_f1=(f1 + f1_negative) / 2,
                roc_auc=float(roc_auc_score(y, scores)),
                average_precision=float(average_precision_score(y, scores)))


def summarize(indices, rows, y, scores, zeros, training_texts):
    idx = np.asarray(indices, dtype=int)
    texts = [rows[i][4] for i in idx]
    unique = set(texts)
    conflict = {rows[i][4] for i in idx if y[i] == 0} & {rows[i][4] for i in idx if y[i] == 1}
    return {
        "n": len(idx), "positive": int(y[idx].sum()), "negative": int((y[idx] == 0).sum()),
        "unique_texts": len(unique), "conflicting_label_texts": len(conflict),
        "exact_train_overlap_rows": sum(t in training_texts for t in texts),
        "exact_train_overlap_distinct": len(unique & training_texts),
        "zero_feature_rows": {k: int(v[idx].sum()) for k, v in zeros.items()},
        "metrics": {m: metrics(y[idx], s[idx]) for m, s in scores.items()},
    }


def main():
    git_rev = COMMIT
    train_path = PROJECT / "data/train.jsonl"
    train = read_jsonl(train_path)
    training_texts = {r["text"] for r in train}
    rows = records()
    y = np.array([r[5] for r in rows], dtype=int)
    # Identical text is encoded once and scored with its original frequency in each test set.
    texts = list(dict.fromkeys(r[4] for r in rows))
    positions = {s: i for i, s in enumerate(texts)}
    inverse = np.array([positions[r[4]] for r in rows])
    print(f"Training on {len(train)} CIPD records; scoring {len(rows)} rows.", flush=True)
    unique_scores, unique_zeros, detector = predict(train, texts)
    scores = {k: v[inverse] for k, v in unique_scores.items()}
    zeros = {k: v[inverse] for k, v in unique_zeros.items()}
    if any(not np.isfinite(v).all() or (v < 0).any() or (v > 1).any() for v in scores.values()):
        raise ValueError("Invalid detector score")

    names = np.array([r[0] for r in rows])
    langs = np.array([r[3] for r in rows])
    groups = {
        "cipd": names == "cipd",
        "shuangsuo_zh_hans": (names == "shuangsuo") & (langs == "zh-Hans"),
        "qianmo_zh": names == "qianmo",
        "zhipi_v3_zh": (names == "zhipi") & (langs == "zh"),
    }
    other_groups = {
        "shuangsuo_all_languages": names == "shuangsuo",
        "zhipi_v3_all_languages": names == "zhipi",
        "cipd_exact_unseen": (names == "cipd") & np.array([r[4] not in training_texts for r in rows]),
    }
    result = {}
    for group, mask in {**groups, **other_groups}.items():
        idx = np.flatnonzero(mask)
        result[group] = summarize(idx, rows, y, scores, zeros, training_texts)
        # Sensitivity check: weight each previously unseen (text, label) pair once.
        if group in PRIMARY:
            unique_new = {}
            for i in idx:
                text = rows[i][4]
                if text not in training_texts:
                    unique_new.setdefault((text, int(y[i])), i)
            if sum(mask) != len(unique_new):
                dedup_idx = list(unique_new.values())
                result[group + "_unique_unseen"] = summarize(dedup_idx, rows, y, scores, zeros, training_texts)

    archive = json.loads((PROJECT / "results/metrics.json").read_text(encoding="utf-8"))
    archived_check = {}
    for key, values in archive["main"].items():
        m = key.split("_")[0]
        local = result["cipd"]["metrics"][m]
        archived_check[m] = all(round(local["roc_auc" if k == "auc" else k], 4) == v for k,v in values.items())
    payload = {
        "protocol": {"commit": git_rev, "train": "CIPD-Chat data/train.jsonl", "n_train": len(train),
                     "training_labels": dict(Counter(r["label"] for r in train)), "threshold": THRESHOLD,
                     "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
                     "device": "cpu", "model": MODEL_ID, "model_revision": MODEL_REV,
                     "semantic_model_max_tokens": detector._model().max_seq_length,
                     "fusion": "max(M3, M4) with the fixed threshold; first-stage OR only",
                     "external_training_or_calibration": False, "primary": PRIMARY,
                     "external_data": SOURCES, "python": sys.version.split()[0],
                     "versions": {p: version(p) for p in ("torch", "transformers", "sentence-transformers",
                                  "scikit-learn", "scipy", "numpy", "matplotlib", "requests")}},
        "archived_main_match_to_reported_precision": archived_check, "datasets": result,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        stage = Path(tmp)
        (stage / "external_metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                                      allow_nan=False) + "\n", encoding="utf-8")
        with (stage / "external_metrics.csv").open("w", encoding="utf-8-sig", newline="") as out:
            columns = list(result["cipd"]["metrics"]["M1"])
            writer = csv.writer(out)
            writer.writerow(["dataset", "n", "positive", "negative", "model", *columns])
            for group, data in result.items():
                for name, values in data["metrics"].items():
                    writer.writerow([group, data["n"], data["positive"], data["negative"], name,
                                     *(round(values[k], 8) for k in columns)])
        with (stage / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["dataset", "source_row_1based", "record_id", "language", "gold", *METHODS])
            for i, (name, line, key, lang, _, label) in enumerate(rows):
                writer.writerow([name, line, key, lang, label, *(scores[m][i] for m in METHODS)])
        for file in stage.iterdir():
            os.replace(file, OUTPUT / file.name)
    print(f"Saved {len(result)} evaluations; original main metrics match: {archived_check}", flush=True)


if __name__ == "__main__":
    main()
