"""在复现实验目录执行 python src/evaluate_public.py。"""
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sentence_transformers import SentenceTransformer
from methods import channels, rule_score, RULES
from audit import SEED, groups, overlap, intervals

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MODEL = "BAAI/bge-small-zh-v1.5"
REV = "7999e1d3359715c523056ef9478215996d62a620"


def load(part):
    f = ROOT / "data/external" / (part + ".jsonl")
    return [json.loads(s) for s in f.read_text("utf8").splitlines()]


def metrics(y, p, threshold=.5):
    tn, fp, fn, tp = map(int, confusion_matrix(
        y, p >= threshold, labels=[0, 1]).ravel())
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, auc=auc,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fn else None,
                fpr=fp/(fp+tn) if fp+tn else None)


def mix(pair, w=.5):
    return w * pair[0] + (1-w) * pair[1]


def channels_dict(pair, w=None):
    p = dict(char=pair[0], sem=pair[1], mix=mix(pair))
    if w is not None:
        p["weighted"] = mix(pair, w)
    return p


def scores(y, prob, idx=slice(None)):
    return {k: metrics(y[idx], v[idx]) for k, v in prob.items()}


def cv(x, emb, y, pool, g=None):
    cv_type = StratifiedKFold if g is None else StratifiedGroupKFold
    folds = cv_type(5, shuffle=True, random_state=SEED)
    out = np.zeros((2, len(pool)))
    log = []
    for a, b in folds.split(pool, y[pool], g):
        if g is not None:
            assert not set(g[a]).intersection(g[b])
        out[:, b] = channels(x, emb, y, pool[a], pool[b])
        log.append(dict(n=len(b), scores=scores(
            y[pool[b]], channels_dict(out[:, b]))))
    return out, log


def old_weight(y, pair):
    # 原方法作为对照，平分取较小字符权重。
    grid = []
    for i in range(21):
        m = metrics(y, mix(pair, i/20))
        grid.append(dict(w=i/20, f1=m["f1"], fpr=m["fpr"],
                         score=m["f1"]-m["fpr"]))
    return max(grid, key=lambda a: a["score"])["w"], grid


def cutoff(y, p):
    def key(i):
        m = metrics(y, p, i/20)
        return m["f1"]-m["fpr"], -abs(i-10), -i
    return max(range(1, 20), key=key) / 20


def main():
    train, test, valid, extra = map(load, (
        "shuanguo_train", "shuanguo_test", "shuanguo_validation",
        "cipd_test"))
    data = train + test + valid
    assert len({r["id"] for r in data}) == len(data)
    assert len({r["text"] for r in data}) == len(data)
    assert all(not r["hard_negative"] or not r["label"] for r in data)
    data += extra
    x = np.array([r["text"] for r in data], dtype=object)
    y = np.array([r["label"] for r in data])
    kind = np.array([r.get("attack_type") for r in data])
    idx = np.cumsum([len(train), len(test), len(valid)])
    tr, te, va, ex = np.split(np.arange(len(data)), idx)
    local = os.getenv("BGE_PATH")
    model = SentenceTransformer(local or MODEL, device="cpu",
                                revision=None if local else REV)
    # 冻结编码器，按划分独立进行前向计算。不更新参数。
    emb = np.vstack([model.encode(x[t].tolist(), batch_size=64,
                     normalize_embeddings=True, show_progress_bar=False)
                     for t in (tr, te, va, ex)])
    assert emb.shape == (len(data), 512)
    g = groups(x[tr])
    gp, log = cv(x, emb, y, tr, g)
    grouped = dict(groups=len(set(g)), folds=log,
                   scores=scores(y[tr], channels_dict(gp)))

    def fit(pool, target):
        # 权重、阈值只用训练池的折外预测确定。
        oof, _ = cv(x, emb, y, pool)
        w, grid = old_weight(y[pool], oof)
        o = channels_dict(oof, w)
        cut = {k: cutoff(y[pool], v) for k, v in o.items()}
        p = channels_dict(channels(x, emb, y, pool, target), w)
        p["rule"] = np.array([rule_score(t) for t in x[target]])
        info = dict(n_train=len(pool), n_test=len(target),
                    w=w, grid=grid, oof=scores(y[pool], o))
        return info, p, cut

    target = np.r_[te, va, ex]
    base, full, cut = fit(tr, target)
    base["n_test"] = len(te)
    prob = {k: p[:len(te)] for k, p in full.items()}
    yt = y[te]
    base["scores"] = scores(yt, prob)
    pair = np.vstack([prob["mix"], prob["sem"]])
    base["ci"] = intervals(yt, pair, groups(x[te]))
    base["one_match"] = metrics(yt, (prob["rule"] > 0).astype(int))
    sens = {k: dict(threshold=t, scores=metrics(yt, prob[k], t))
            for k, t in cut.items()}
    stress = {}
    start = 0
    for name, ids in zip(("test", "validation", "cipd"), (te, va, ex)):
        audit, keep = overlap(x[tr], x[ids])
        ids2 = np.arange(start, start+len(ids))
        start += len(ids)
        stress[name] = dict(n=len(ids), pos=int(y[ids].sum()),
            overlap=audit, scores=scores(y[target], full, ids2),
            distant=scores(y[target], full, ids2[keep]))
    held = {}
    for h in sorted(set(kind[tr][y[tr] == 1])):
        pool = tr[kind[tr] != h]
        use = te[(kind[te] == h) | (yt == 0)]
        info, tmp, _ = fit(pool, use)
        info["scores"] = scores(y[use], tmp)
        held[h] = info
    avg = {k: float(np.mean([d["scores"][k]["f1"]
                             for d in held.values()])) for k in prob}

    def subset(mask):
        return dict(n=int(mask.sum()), pos=int(yt[mask].sum()),
                    scores=scores(yt, prob, mask))

    def by(field):
        a = np.array([r[field] for r in test])
        return {v: subset(a == v) for v in sorted(set(a))}

    hard = subset(np.array([r["hard_negative"] for r in test]))
    result = dict(seed=SEED, threshold=.5, n_rules=len(RULES),
        main=base, grouped=grouped, stress=stress, held=held, mean=avg,
        form=by("obfuscation"), lang=by("language"), hard=hard,
        sensitivity=sens)
    OUT.mkdir(exist_ok=True)
    start = 0
    for split in ("test", "validation", "cipd"):
        n = stress[split]["n"]
        name = "predictions" if split == "test" else split
        with (OUT / (name+".jsonl")).open("w", encoding="utf8") as f:
            for j in range(n):
                i = start + j
                v = {k: float(p[i]) for k, p in full.items()}
                r = dict(**data[target[i]], scores=v,
                         pred=int(v["mix"] >= .5))
                print(json.dumps(r, ensure_ascii=False), file=f)
        start += n
    path = OUT / "public_eval.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False),
                    encoding="utf8")
    print("F1", {k: v["f1"] for k, v in base["scores"].items()})
    print("Intervals", base["ci"])


if __name__ == "__main__":
    main()
