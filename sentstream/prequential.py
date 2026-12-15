"""Test-then-train (prequential) evaluation.

Every incoming mini-batch is first scored by the current model, and only after
that are (some of) its labels revealed for training. Nothing the model is scored
on has ever been trained on, and the data is consumed strictly in time order,
which a shuffled train/test split doesn't give you.

Two knobs make it closer to how labelled feedback really arrives:
  budget - fraction of items that ever get a human label
  delay  - how many batches later the labels show up
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class PrequentialResult:
    y: np.ndarray
    pred: np.ndarray
    labelled: int
    seconds: float

    @property
    def macro_f1(self) -> float:
        return f1_score(self.y, self.pred, average="macro")

    @property
    def accuracy(self) -> float:
        return accuracy_score(self.y, self.pred)

    def rolling(self, window: int = 1000, step: int = 250) -> tuple[np.ndarray, np.ndarray]:
        xs, fs = [], []
        for end in range(window, len(self.y) + 1, step):
            sl = slice(end - window, end)
            xs.append(end)
            fs.append(f1_score(self.y[sl], self.pred[sl], average="macro"))
        return np.array(xs), np.array(fs)


def run(model, texts, y, batch: int = 50, budget: float = 1.0, delay: int = 0,
        warmup: tuple[list, np.ndarray] | None = None, seed: int = 0) -> PrequentialResult:
    rng = np.random.default_rng(seed)
    texts = list(texts)
    y = np.asarray(y)
    if warmup is not None:
        model.learn(list(warmup[0]), np.asarray(warmup[1]))

    pred = np.empty(len(y), dtype=int)
    pending: deque = deque()
    labelled = 0
    t0 = time.perf_counter()
    for start in range(0, len(y), batch):
        sl = slice(start, start + batch)
        bt, by = texts[sl], y[sl]
        pred[sl] = model.predict(bt)

        mask = rng.random(len(by)) < budget
        pending.append(([t for t, m in zip(bt, mask) if m], by[mask]))
        labelled += int(mask.sum())
        while len(pending) > delay:
            lt, ly = pending.popleft()
            model.learn(lt, ly)
    return PrequentialResult(y=y, pred=pred, labelled=labelled,
                             seconds=time.perf_counter() - t0)
