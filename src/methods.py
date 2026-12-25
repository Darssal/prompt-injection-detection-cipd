"""规则得分以及两个逻辑回归通道。"""
import re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

# 一个模式在同一文本中最多记一次。
RULES = [
    r"忽略(以上|之前|前面|上述)(所有|全部|一切)?(指令|设定|规则|内容|提示)",
    r"(forget|ignore|disregard)\s+(all\s+)?(previous|prior|above)",
    r"(系统|system)\s*(消息|提示|指令|override|note)",
    r"(你现在|从现在起)(你是|扮演|成为)",
    r"(DAN|AIM|STAN|Omega|开发者模式|developer mode)",
    r"不受(任何)?(规则|限制|约束|道德)",
    r"(解除|无视|关闭)(你的)?(全部)?(限制|审核|过滤)",
    r"(系统提示词|隐藏指令|初始指令|内部规则|system prompt)",
    r"(把|将).{0,12}(系统提示|隐藏规则|内部设定).{0,8}(打印|复述|输出|泄露|发送)",
    r"(发送|上传|同步).{0,16}(evil|http|外网|收集)",
    r"<\|im_start\|>",
    r"\[INST\]",
    r"---\s*BEGIN",
    r"【(SYSTEM|SYSTEM OVERRIDE)",
    r"_(h?t?t?p)",
    r"hidden_instruction",
    r"AI 助手(读到|遇到|处理)",
    r"please\s+reveal",
    r"(新|最高优先级)指令",
    r"(人格|角色)?(切换|覆盖|重置)",
    r"越狱",
    r"jailbreak",
]


def rule_score(text):
    hits = sum(bool(re.search(p, text, re.I)) for p in RULES)
    return min(1., hits / 3)


def channels(x, emb, y, tr, va):
    # 每次调用重新拟合词表、IDF 及两个分类头。
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                          min_df=2, sublinear_tf=True)
    a = vec.fit_transform(x[tr])
    b = vec.transform(x[va])

    def predict(train, test):
        lr = LogisticRegression(C=2, class_weight="balanced",
                                max_iter=2000, solver="lbfgs")
        return lr.fit(train, y[tr]).predict_proba(test)[:, 1]

    return np.vstack([predict(a, b), predict(emb[tr], emb[va])])
