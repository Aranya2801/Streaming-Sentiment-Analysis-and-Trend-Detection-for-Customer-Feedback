"""Sentiment models that can sit inside a stream.

All of them share two methods:
    predict(texts) -> int labels (0=neg, 1=neutral, 2=pos)
    learn(texts, y) -> update with whatever labels have arrived

The online models hash features, so there is no vocabulary to rebuild and new
slang ("#unitedfail") gets a slot the moment it appears.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB

CLASSES = np.array([0, 1, 2])


class _Hashed:
    def __init__(self, n_features: int = 2**18, char: bool = True, nonneg: bool = False):
        kw = dict(n_features=n_features, alternate_sign=not nonneg, lowercase=False)
        self.word = HashingVectorizer(ngram_range=(1, 2), token_pattern=r"[^\s]+", **kw)
        # char n-grams help a lot with misspellings and elongations on twitter
        self.char = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), **kw) if char else None

    def X(self, texts):
        a = self.word.transform(texts)
        if self.char is None:
            return a
        return sp.hstack([a, self.char.transform(texts)]).tocsr()


class OnlineSGD(_Hashed):
    """Logistic regression trained by SGD, one mini-batch at a time."""

    name = "online-sgd"

    def __init__(self, alpha: float = 3e-5, epochs: int = 3, classes=CLASSES, **kw):
        super().__init__(**kw)
        self.classes = np.asarray(classes)
        self.clf = SGDClassifier(loss="log_loss", alpha=alpha, learning_rate="optimal",
                                 class_weight=None, random_state=0)
        self.epochs = epochs  # a couple of passes over each new batch; cheap and it helps early on
        self.seen = 0

    def predict(self, texts):
        if self.seen == 0:
            return np.zeros(len(texts), dtype=int)  # prior: most feedback is negative
        return self.clf.predict(self.X(texts))

    def predict_proba(self, texts):
        if self.seen == 0:
            p = np.zeros((len(texts), len(self.classes)))
            p[:, 0] = 1.0
            return p
        return self.clf.predict_proba(self.X(texts))

    def learn(self, texts, y):
        if len(texts) == 0:
            return
        X = self.X(texts)
        for _ in range(self.epochs):
            self.clf.partial_fit(X, y, classes=self.classes)
        self.seen += len(texts)


class OnlinePA(_Hashed):
    """Passive-aggressive (PA-I). sklearn 1.8 folded it into SGDClassifier."""

    name = "online-pa"

    def __init__(self, C: float = 1.0, **kw):
        super().__init__(**kw)
        self.clf = SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=C,
                                 random_state=0)
        self.seen = 0

    def predict(self, texts):
        if self.seen == 0:
            return np.zeros(len(texts), dtype=int)
        return self.clf.predict(self.X(texts))

    def learn(self, texts, y):
        if len(texts) == 0:
            return
        self.clf.partial_fit(self.X(texts), y, classes=CLASSES)
        self.seen += len(texts)


class OnlineNB(_Hashed):
    name = "online-nb"

    def __init__(self, alpha: float = 0.03, **kw):
        kw.setdefault("char", False)
        super().__init__(nonneg=True, **kw)
        # NB wants raw presence counts, not l2-normalised rows
        self.word.set_params(norm=None, binary=True)
        self.clf = MultinomialNB(alpha=alpha)
        self.seen = 0

    def predict(self, texts):
        if self.seen == 0:
            return np.zeros(len(texts), dtype=int)
        return self.clf.predict(self.X(texts))

    def learn(self, texts, y):
        if len(texts) == 0:
            return
        self.clf.partial_fit(self.X(texts), y, classes=CLASSES)
        self.seen += len(texts)


class Vader:
    """Lexicon baseline. Needs no labels at all, which is its whole appeal."""

    name = "vader"

    def __init__(self, pos: float = 0.05, neg: float = -0.05):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self.sia = SentimentIntensityAnalyzer()
        self.pos, self.neg = pos, neg

    def score(self, texts):
        return np.array([self.sia.polarity_scores(t)["compound"] for t in texts])

    def predict(self, texts):
        s = self.score(texts)
        return np.where(s >= self.pos, 2, np.where(s <= self.neg, 0, 1))

    def learn(self, texts, y):
        pass


class PeriodicBatch:
    """TF-IDF + logistic regression, refit from scratch every `every` new labels.

    This is what most teams actually run: a nightly retrain. It's the baseline the
    online models need to beat (or at least match at a fraction of the cost).
    """

    name = "batch-retrain"

    def __init__(self, every: int = 1000, window: int | None = None, C: float = 16.0):
        self.every, self.window, self.C = every, window, C
        self.buf_t: list[str] = []
        self.buf_y: list[int] = []
        self.since_fit = 0
        self.model = None
        self.n_fits = 0

    def _fit(self):
        t, y = self.buf_t, self.buf_y
        if self.window:
            t, y = t[-self.window:], y[-self.window:]
        if len(set(y)) < 2:
            return
        # min_df=2 throws everything away when only a handful of labels exist yet
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2 if len(t) >= 300 else 1,
                                   sublinear_tf=True, token_pattern=r"[^\s]+")
        X = self.vec.fit_transform(t)
        self.model = LogisticRegression(C=self.C, max_iter=2000)
        self.model.fit(X, y)
        self.since_fit = 0
        self.n_fits += 1

    def predict(self, texts):
        if self.model is None:
            return np.zeros(len(texts), dtype=int)
        return self.model.predict(self.vec.transform(texts))

    def learn(self, texts, y):
        self.buf_t.extend(texts)
        self.buf_y.extend(int(v) for v in y)
        self.since_fit += len(texts)
        if self.model is None or self.since_fit >= self.every:
            self._fit()


def build(name: str, **kw):
    table = {
        "online-sgd": OnlineSGD,
        "online-pa": OnlinePA,
        "online-nb": OnlineNB,
        "vader": Vader,
        "batch-retrain": PeriodicBatch,
    }
    return table[name](**kw)
