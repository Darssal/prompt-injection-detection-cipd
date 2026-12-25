"""Reproduce historical weight selection and its corrected control.

Only the legacy control intentionally fits a character vocabulary before splitting
the training data into folds. It is unsuitable for model selection.
"""
import sys
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "rerun"
sys.path.insert(0, str(ROOT / "src"))
from methods import channels, rule_score, RULES

SEED = 20261118
MODEL = "BAAI/bge-small-zh-v1.5"
REV = "7999e1d3359715c523056ef9478215996d62a620"


def load(part):
    file = ROOT / "data/external" / f"shuanguo_{part}.jsonl"
    return [json.loads(s) for s in file.read_text("utf8").splitlines()]


def metrics(y, p, threshold=.5):
    pred = p >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(
        y, pred, labels=[0, 1]).ravel())
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, auc=auc,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fn else None,
                fpr=fp/(fp+tn) if fp+tn else None)


def fuse(pair, w):
    return w * pair[0] + (1-w) * pair[1]


def select_weight(x, emb, y, pool):
    # pool 只含本轮可用的训练行。每折完全独立拟合。
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros((2, len(pool)))
    for a, b in folds.split(pool, y[pool]):
        oof[:, b] = channels(x, emb, y, pool[a], pool[b])
    grid = []
    for i in range(21):
        m = metrics(y[pool], fuse(oof, i/20))
        grid.append(dict(w=i/20, f1=m["f1"], fpr=m["fpr"],
                         score=m["f1"]-m["fpr"]))
    # 按权重升序搜索，分数相同取较小字符权重。
    return max(grid, key=lambda a: a["score"])["w"], grid, oof


def threshold_check(y, p):
    # 补充对照。相同目标，平分时选离 0.5 较近、再较小的阈值。
    def key(i):
        m = metrics(y, p, i/20)
        return m["f1"]-m["fpr"], -abs(i-10), -i
    return max(range(1, 20), key=key) / 20


def paired_interval(y, pred, n=5000):
    # 同一组正、负样本索引用于两模型，保持原样本比例。
    rng = np.random.default_rng(SEED)
    sums = []
    for k in (1, 0):
        ids = np.flatnonzero(y == k)
        draws = rng.choice(ids, size=(n, len(ids)))
        sums.append(pred[:, draws].sum(axis=2))
    tp, fp = sums
    f1 = 2*tp / (tp + fp + y.sum())
    return np.quantile(f1[0]-f1[1], [.025, .975]).tolist()


def legacy_search(x, emb, y, tr):
    """Historical control only. This uses the full training vocabulary."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                          min_df=2, sublinear_tf=True)
    chars = vec.fit_transform(x[tr])
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros((2, len(tr)))
    for a, b in folds.split(tr, y[tr]):
        for k, X in enumerate((chars, emb[tr])):
            model = LogisticRegression(C=2, class_weight="balanced",
                                       max_iter=2000, solver="lbfgs")
            model.fit(X[a], y[tr[a]])
            oof[k, b] = model.predict_proba(X[b])[:, 1]
    grid = []
    for w in np.linspace(0, 1, 21):
        m = metrics(y[tr], fuse(oof, w))
        f1, fpr = round(m["f1"], 4), round(m["fpr"], 4)
        grid.append(dict(w=round(float(w), 2), f1=f1, fpr=fpr,
                         score=round(f1-fpr, 4)))
    return max(grid, key=lambda a: a["score"])["w"], grid


def legacy_summary(w, grid, scores, held, form, lang, hard):
    """Match the historical report schema, omitting wall time."""
    methods = dict(rule="M1_规则", char="M2_字符ngram", sem="M3_语义bge",
                   mix="双通道集成(M2+M3)")

    def summary(row, key):
        return {label: round(row["scores"][model][key], 4)
                for model, label in methods.items()}

    def grouped(groups):
        return {k: dict(summary(g, "f1"), n=g["n"]) for k, g in groups.items()}

    main = {label: {key: round(row[key] or 0., 4) for key in
                    ("precision", "recall", "f1", "fpr", "auc")}
            for name, label in methods.items() for row in [scores[name]]}
    lofo = {k: summary(v, "f1") for k, v in held.items()}
    means = {k: round(float(np.mean([r[k] for r in lofo.values()])), 3)
             for k in methods.values()}
    return {"weight_sensitivity_oof": grid, "main": main, "lofo": lofo,
            "lofo_avg": means, "decay": grouped(form), "by_language": grouped(lang),
            "hard_negative": {"n": hard["n"], "误报率": summary(hard, "fpr")},
            "blend_weight_char": w}


def main():
    train, valid, test = map(load, ("train", "validation", "test"))
    parts = train + valid + test
    assert len({r["id"] for r in parts}) == len(parts)
    assert len({r["text"] for r in parts}) == len(parts)
    assert all(not r["hard_negative"] or r["label"] == 0
               for r in parts)
    # 官方验证集仅做数据检查。冻结编码器不参与监督训练。
    rows = train + test
    x = np.array([r["text"] for r in rows], dtype=object)
    y = np.array([r["label"] for r in rows])
    kind = np.array([r["attack_type"] for r in rows])
    tr = np.arange(len(train))
    te = np.arange(len(train), len(rows))
    local = os.getenv("BGE_PATH")
    model = SentenceTransformer(local or MODEL, device="cpu",
                                revision=None if local else REV)
    emb = model.encode(x.tolist(), batch_size=64,
                       normalize_embeddings=True,
                       show_progress_bar=False)
    assert emb.shape == (len(rows), 512)

    def evaluate(pool, target):
        w, grid, oof = select_weight(x, emb, y, pool)
        pair = channels(x, emb, y, pool, target)
        rules = np.array([rule_score(t) for t in x[target]])
        prob = dict(rule=rules, char=pair[0], sem=pair[1],
                    mix=fuse(pair, w))
        score = {k: metrics(y[target], p) for k, p in prob.items()}
        return dict(n_train=len(pool), n_test=len(target), w=w,
                    grid=grid, scores=score), prob, oof

    legacy_w, legacy_grid = legacy_search(x, emb, y, tr)
    base, prob, oof = evaluate(tr, te)
    yt = y[te]
    base["f1_diff_ci"] = paired_interval(
        yt, np.vstack([prob["mix"], prob["sem"]]) >= .5)
    base["one_match"] = metrics(yt, (prob["rule"] > 0).astype(int))
    # 单独考察调决策阈值能否减少误报。主实验不变。
    sensitivity = {}
    for name, v in zip(("char", "sem", "mix"),
                       (oof[0], oof[1], fuse(oof, base["w"]))):
        t = threshold_check(y[tr], v)
        sensitivity[name] = dict(threshold=t,
                                 scores=metrics(yt, prob[name], t))
    held = {}
    legacy_held = {}
    for h in sorted(set(kind[tr][y[tr] == 1])):
        pool = tr[kind[tr] != h]
        target = te[(kind[te] == h) | (yt == 0)]
        held[h], held_prob, _ = evaluate(pool, target)
        # Original experiment retained the full-training weight for all classes.
        legacy_held[h] = {"scores": dict(held[h]["scores"])}
        p = fuse((held_prob["char"], held_prob["sem"]), legacy_w)
        legacy_held[h]["scores"]["mix"] = metrics(y[target], p)
    avg = {k: float(np.mean([v["scores"][k]["f1"]
                             for v in held.values()])) for k in prob}

    def subset(mask, probs=prob):
        return dict(n=int(mask.sum()), pos=int(yt[mask].sum()),
                    scores={k: metrics(yt[mask], p[mask])
                            for k, p in probs.items()})

    def groups(field, probs=prob):
        arr = np.array([r[field] for r in test])
        return {str(v): subset(arr == v, probs) for v in sorted(set(arr))}

    hard = subset(np.array([r["hard_negative"] for r in test]))
    result = dict(seed=SEED, threshold=.5, n_rules=len(RULES),
                  n_valid=len(valid), main=base, held=held, mean=avg,
                  form=groups("obfuscation"), lang=groups("language"),
                  hard=hard, sensitivity=sensitivity)
    old_prob = dict(prob, mix=fuse((prob["char"], prob["sem"]), legacy_w))
    old_main = {k: metrics(yt, p) for k, p in old_prob.items()}
    old_hard = subset(np.array([r["hard_negative"] for r in test]), old_prob)
    legacy = legacy_summary(legacy_w, legacy_grid, old_main, legacy_held,
                            groups("obfuscation", old_prob),
                            groups("language", old_prob), old_hard)
    OUT.mkdir(exist_ok=True)
    (OUT / "legacy.json").write_text(
        json.dumps(legacy, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8")
    with (OUT / "foldwise_rows.jsonl").open("w", encoding="utf8") as f:
        for i, r in enumerate(test):
            val = {k: float(p[i]) for k, p in prob.items()}
            row = {k: r[k] for k in ("id", "label", "language", "attack_type",
                                      "obfuscation", "hard_negative")}
            row.update(scores=val, pred=int(val["mix"] >= .5))
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)
    path = OUT / "foldwise.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False),
                    encoding="utf8")
    print("Historical control, for diagnosis only: w =", legacy_w)
    print("Foldwise w =", base["w"], "test =", base["scores"])
    print("held-out averages =", avg, "F1 diff CI =", base["f1_diff_ci"])


if __name__ == "__main__":
    main()
