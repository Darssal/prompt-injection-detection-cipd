"""分组仅用于划分与审计，不改变分类器读取的原文。"""
import unicodedata as ud
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse.csgraph import connected_components

SEED = 20261118


def vertices(x):
    text = [ud.normalize("NFKC", t).casefold() for t in x]
    return ["".join(c for c in t if c.isalnum()) for t in text]


def matrix(x):
    # 三元组的二值指示向量，单位化后点积为余弦相似度。
    v = CountVectorizer(analyzer="char", ngram_range=(3, 3),
                        binary=True, lowercase=False)
    return normalize(v.fit_transform(vertices(x)))


def groups(x):
    a = matrix(x)
    graph = (a @ a.T) >= 0.75
    return connected_components(graph, directed=False)[1]


def overlap(train, target):
    # 仅为统计近邻构建共享坐标，绝不送入预测器。
    a = matrix(np.concatenate([train, target]))
    n = len(train)
    adj = (a[n:] @ a[:n].T) >= 0.75
    raw, norm = set(train), set(vertices(train))
    clean = np.array([t in norm for t in vertices(target)])
    near = (adj.getnnz(axis=1) > 0) | clean
    return dict(exact=sum(t in raw for t in target),
                normalized=int(clean.sum()), near=int(near.sum())), ~near


def intervals(y, pair, g, n=5000):
    # pair 按等权、语义排列。重采样时保留两路的同一行。
    rng = np.random.default_rng(SEED)
    pred = pair >= .5

    def summary(tp, fp, pos):
        f = 2 * tp / (tp + fp + pos)
        return np.quantile(f[0]-f[1], [.025, .975]).tolist()

    sums = []
    for k in (1, 0):
        idx = np.flatnonzero(y == k)
        draw = rng.choice(idx, size=(n, len(idx)))
        sums.append(pred[:, draw].sum(axis=2))
    by_row = summary(*sums, y.sum())
    ng = int(g.max()) + 1
    draw = rng.integers(ng, size=(n, ng))

    def totals(z):
        return np.bincount(g, weights=z)[draw].sum(axis=1)

    tp, fp = [np.array([totals(v * (y == k)) for v in pred])
              for k in (1, 0)]
    return dict(row=by_row, group=summary(tp, fp, totals(y)),
                n_groups=ng, draws=n)
