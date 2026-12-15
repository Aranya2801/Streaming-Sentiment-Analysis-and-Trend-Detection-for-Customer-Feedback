"""The streaming monitor that ties everything together.

For each piece of feedback:
  1. predict sentiment (and, if it's negative, the issue type)
  2. feed "is negative" into a CUSUM per group (e.g. per airline / product)
  3. feed "is issue k" into a CUSUM per (group, issue) for negative items
  4. on an alarm, attach the words that are over-represented right now
  5. if a human label comes with the item, learn from it

Baselines are learned, not configured: each detector spends its first
`baseline_n` items estimating the normal rate, then gets a threshold calibrated by
simulation for that rate and the requested false-alarm budget. After an alarm the
detector re-baselines, so a new normal doesn't keep firing.

CUSUM is the only detector used here because it came out best (or tied best) in
experiments/02_change_detection.py once false-alarm rates were matched.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import bursts
from .detectors import CUSUM, calibrate_long
from .text import clean


@lru_cache(maxsize=256)
def cusum_threshold(p0: float, arl0: int, delta: float = 0.10, ratio: float | None = None,
                    n: int = 200) -> float:
    """Threshold giving roughly `arl0` items between false alarms at rate p0."""
    return calibrate_long(lambda k: CUSUM(p0, delta=delta, ratio=ratio, n=k),
                          lambda rng, k, L: (rng.random((k, L)) < p0).astype(float),
                          n=n, total=3 * arl0, arl0=arl0)


class _Watch:
    """One CUSUM with its own baseline phase."""

    def __init__(self, arl0: int, baseline_n: int, delta: float = 0.10,
                 ratio: float | None = None):
        self.arl0, self.baseline_n = arl0, baseline_n
        self.delta, self.ratio = delta, ratio
        self.reset()

    def reset(self):
        self.buf: list[float] = []
        self.det: CUSUM | None = None
        self.h = np.inf
        self.p0 = None

    def update(self, x: float) -> bool:
        if self.det is None:
            self.buf.append(x)
            if len(self.buf) >= self.baseline_n:
                # Use an upper bound on the baseline rate, not the point estimate.
                # With a few hundred items the estimate is off by a couple of
                # points, and if it comes out low the CUSUM is effectively tuned
                # to fire on normal traffic. One standard error up fixed most of
                # the false alarms I saw in replays. The +1/+2 keeps a quiet
                # baseline (p0 ~ 0) from making the first complaint an incident.
                n = len(self.buf)
                p = (sum(self.buf) + 1) / (n + 2)
                self.p0 = float(np.clip(p + np.sqrt(p * (1 - p) / n), 0.01, 0.95))
                p0r = round(self.p0, 2) or 0.01
                self.det = CUSUM(p0r, delta=self.delta, ratio=self.ratio)
                self.h = cusum_threshold(p0r, self.arl0, self.delta, self.ratio)
            return False
        s = float(self.det.update(np.array([x]))[0])
        if s > self.h:
            self.reset()
            return True
        return False


@dataclass
class Alert:
    time: object
    group: str
    kind: str  # "negative-share" or an issue name
    baseline: float
    recent: float
    terms: list[str] = field(default_factory=list)

    def as_dict(self):
        return {"time": str(self.time), "group": self.group, "kind": self.kind,
                "baseline": round(self.baseline, 3), "recent": round(self.recent, 3),
                "terms": self.terms}


class Monitor:
    def __init__(self, sentiment, issues=None, issue_names=None, arl0: int = 5000,
                 issue_arl0: int | None = None, baseline_n: int = 400,
                 learn_every: int = 50, explain_window: int = 150):
        self.sentiment = sentiment
        self.issues = issues
        self.issue_names = list(issue_names or [])
        self.arl0 = arl0
        # Bonferroni-style: each issue watch gets a proportionally longer ARL0 so
        # the whole set of issue detectors alarms falsely about as often as one.
        self.issue_arl0 = issue_arl0 or arl0 * max(1, len(self.issue_names))
        self.baseline_n = baseline_n
        self.learn_every = learn_every
        self.neg_watch: dict[str, _Watch] = {}
        self.issue_watch: dict[tuple[str, int], _Watch] = {}
        self.recent_neg: dict[str, deque] = {}
        self.recent_x: dict[str, deque] = {}
        self.recent_issue: dict[str, deque] = {}
        self._bg_queue: deque = deque()
        self.background: Counter = Counter()
        self.explain_window = explain_window
        self._lt: list[str] = []
        self._ly: list[int] = []
        self.n = 0
        self.alerts: list[Alert] = []

    # -- internals -------------------------------------------------------
    def _watch(self, table, key, arl0, **design):
        if key not in table:
            table[key] = _Watch(arl0, self.baseline_n, **design)
        return table[key]

    def _explain(self, group):
        return bursts.top_terms(list(self.recent_neg[group]), self.background)

    def _remember_negative(self, group, text):
        self.recent_neg.setdefault(group, deque(maxlen=self.explain_window)).append(text)
        # background lags the recent window so the two don't overlap much
        self._bg_queue.append(text)
        if len(self._bg_queue) > 2 * self.explain_window:
            self.background.update(bursts.count([self._bg_queue.popleft()]))

    # -- public ----------------------------------------------------------
    def snapshot(self) -> dict:
        groups = {}
        for g, w in self.neg_watch.items():
            rx = self.recent_x.get(g, [])
            groups[g] = {
                "recent_negative_share": round(float(np.mean(rx)), 3) if len(rx) else None,
                "baseline": None if w.p0 is None else round(w.p0, 3),
                "cusum": None if w.det is None else round(float(w.det.s[0]), 3),
                "threshold": None if w.det is None else round(float(w.h), 3),
                "warming_up": w.det is None,
            }
        return {"processed": self.n, "alerts": len(self.alerts), "groups": groups}

    def process(self, text: str, time=None, group: str = "all", label: int | None = None):
        c = clean(text)
        pred = int(self.sentiment.predict([c])[0])
        neg = 1.0 if pred == 0 else 0.0
        out = {"time": str(time), "group": group, "sentiment": pred, "issue": None, "alerts": []}
        self.n += 1

        rx = self.recent_x.setdefault(group, deque(maxlen=self.explain_window))
        rx.append(neg)
        w = self._watch(self.neg_watch, group, self.arl0, delta=0.10)
        p0 = w.p0
        if w.update(neg):
            a = Alert(time, group, "negative-share", p0, float(np.mean(rx)))
            self.alerts.append(a)
            out["alerts"].append(a)

        if neg:
            self._remember_negative(group, c)
            if self.issues is not None and self.issue_names:
                k = int(self.issues.predict([c])[0])
                out["issue"] = self.issue_names[k]
                ri = self.recent_issue.setdefault(group, deque(maxlen=self.explain_window))
                ri.append(k)
                for j in range(len(self.issue_names)):
                    wj = self._watch(self.issue_watch, (group, j), self.issue_arl0, ratio=2.0)
                    p0j = wj.p0
                    if wj.update(1.0 if j == k else 0.0):
                        share = float(np.mean([v == j for v in ri]))
                        a = Alert(time, group, self.issue_names[j], p0j, share)
                        self.alerts.append(a)
                        out["alerts"].append(a)

        for a in out["alerts"]:
            a.terms = self._explain(group) if group in self.recent_neg else []

        if label is not None:
            self._lt.append(c)
            self._ly.append(int(label))
            if len(self._lt) >= self.learn_every:
                self.sentiment.learn(self._lt, np.array(self._ly))
                self._lt, self._ly = [], []
        out["alerts"] = [a.as_dict() for a in out["alerts"]]
        return out
