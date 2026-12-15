"""Issue types for negative feedback.

Two ways to tag a complaint with an issue:
  - a learned classifier (OnlineSGD over the 9 annotated reasons)
  - hand-written keyword rules, which is honestly what a lot of support teams
    start with, so it's the baseline here

The rules were written by reading ~200 tweets from the *first* half of the
timeline only. They're deliberately not tuned beyond that.
"""

from __future__ import annotations

import re

import numpy as np

from .data import REASONS

# order matters: first match wins (more specific issues first)
RULES = [
    ("Damaged Luggage", r"\b(damaged|broken|ripped|torn|destroyed)\b.*\b(bag|bags|luggage|suitcase|stroller)\b|\b(bag|luggage|suitcase)\b.*\b(damaged|broken|ripped)\b"),
    ("Lost Luggage", r"\b(lost|missing|where is my|delayed)\b.*\b(bag|bags|luggage|suitcase)\b|\bbaggage claim\b|\b(bag|bags|luggage)\b"),
    ("Cancelled Flight", r"cancel+ed|cancel+ation|cancel+ing|\bcancel\b|flight ?led|flightled"),
    ("Late Flight", r"\bdelay|\blate\b|\bhours?\b|\bwaiting\b|missed (my )?connection|on the tarmac|sitting on"),
    ("Flight Booking Problems", r"\bbook(ing|ed)?\b|reservation|\bchange fee|\bwebsite\b|\bapp\b|\brebook|\bconfirmation\b|\bseat assignment"),
    ("longlines", r"\bline\b|\blines\b|\bqueue\b|\bcheck ?in\b.*\b(long|wait)"),
    ("Flight Attendant Complaints", r"flight attendant|\bfa\b|\bcrew\b|\bstewardess|\bgate agent\b"),
    ("Bad Flight", r"\bseat\b|\bseats\b|legroom|\bwifi\b|\bwi-fi\b|\bentertainment\b|\bfood\b|\bdirty\b|\bcold\b|\bhot\b|\bturbulence"),
    ("Customer Service Issue", r"\bhold\b|\bcall\b|\bphone\b|\bcustomer service\b|\bno one\b|\bnobody\b|\brespond|\bhelp\b|\bagent\b|\brude\b"),
]
_COMPILED = [(REASONS.index(name), re.compile(pat)) for name, pat in RULES]
FALLBACK = REASONS.index("Customer Service Issue")  # the catch-all complaint


def rule_issue(text: str) -> int:
    t = text.lower()
    for k, rx in _COMPILED:
        if rx.search(t):
            return k
    return FALLBACK


def rule_issues(texts) -> np.ndarray:
    return np.array([rule_issue(t) for t in texts])


def train_classifier(texts, y, batch: int = 50):
    """OnlineSGD over the issue labels with sqrt-inverse-frequency class weights.

    Plain weighting let the model ignore the rare issues entirely (it never once
    predicted "Damaged Luggage"). Full inverse frequency over-corrects. The square
    root was best on a split inside the training half (macro-F1 0.45 -> 0.49).
    """
    from .models import OnlineSGD

    y = np.asarray(y)
    k = len(REASONS)
    cnt = np.bincount(y, minlength=k)
    weights = {i: float(np.sqrt(len(y) / (k * max(c, 1)))) for i, c in enumerate(cnt)}
    m = OnlineSGD(classes=np.arange(k))
    m.clf.set_params(class_weight=weights)
    texts = list(texts)
    for s in range(0, len(texts), batch):
        m.learn(texts[s:s + batch], y[s:s + batch])
    return m
