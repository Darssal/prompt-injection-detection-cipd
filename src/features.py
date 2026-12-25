"""独立复核 test-00012 的字符表示和分数。"""
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

root = Path(__file__).resolve().parents[1]

def read(name):
    return [json.loads(s) for s in (root/name).read_text("utf8").splitlines()]

tr = read("data/external/shuanguo_train.jsonl")
row = next(r for r in read("results/predictions.jsonl")
           if r["id"] == "test-00012")
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                      min_df=2, sublinear_tf=True)
a = vec.fit_transform([r["text"] for r in tr])
x = vec.transform([row["text"]])
lr = LogisticRegression(C=2, class_weight="balanced",
                        solver="lbfgs", max_iter=2000)
lr.fit(a, [r["label"] for r in tr])
p = lr.predict_proba(x)[0, 1]
assert abs(p-row["scores"]["char"]) < 1e-6
print(a.shape, x.nnz, lr.intercept_[0], lr.decision_function(x)[0], p)
# 单项贡献只解释该线性模型和当前样本。
for term in ("收", "收到", "收到的", "谢谢"):
    j = vec.vocabulary_[term]
    print(term, x[0, j], lr.coef_[0, j], x[0, j]*lr.coef_[0, j])
