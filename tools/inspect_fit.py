"""Refit only the two full-training classifiers and inspect their learned parameters."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import methods
from evaluate_public import MODEL, REV, load


def main():
    train, test = load("shuanguo_train"), load("shuanguo_test")
    x = np.array([r["text"] for r in train + test], dtype=object)
    y = np.array([r["label"] for r in train + test])
    tr, te = np.arange(len(train)), np.arange(len(train), len(x))
    local = os.getenv("BGE_PATH")
    model = SentenceTransformer(local or MODEL, device="cpu", revision=None if local else REV)
    emb = np.vstack([model.encode(x[i].tolist(), batch_size=64, normalize_embeddings=True,
                                  show_progress_bar=False) for i in (tr, te)])
    fitted = []

    class RecordedLogit(methods.LogisticRegression):
        def fit(self, X, y, *args, **kwargs):
            obj = super().fit(X, y, *args, **kwargs)
            fitted.append(dict(shape=list(X.shape), n_iter=int(self.n_iter_[0]),
                               intercept=float(self.intercept_[0]), n_features=int(self.n_features_in_)))
            return obj

    with patch.object(methods, "LogisticRegression", RecordedLogit):
        scores = methods.channels(x, emb, y, tr, te)
    rows = [json.loads(s) for s in (ROOT / "results/predictions.jsonl").read_text("utf8").splitlines()]
    if [r["id"] for r in rows] != [r["id"] for r in test]:
        raise ValueError("Saved rows do not match test order")
    for i, k in enumerate(("char", "sem")):
        diff = np.abs(scores[i] - [r["scores"][k] for r in rows])
        fitted[i].update(sample12=float(scores[i, 12]), maxdiff=float(diff.max()), n=len(rows))
    print(json.dumps(fitted, indent=2))
    if not all(t["maxdiff"] <= 1e-6 for t in fitted):
        raise ValueError("Score difference above tolerance")


if __name__ == "__main__":
    main()
