"""Which words are suddenly over-represented?

An alarm that only says "negative share is up" is not much use to whoever gets
it. This module compares the recent window of complaints with everything seen
before it and ranks words by the weighted log-odds ratio with an informative
Dirichlet prior (Monroe, Colaresi & Quinn 2008, "Fightin' Words"). Compared with
raw frequency it doesn't just return "flight" and "help" every time, and compared
with a plain ratio it doesn't get excited about a word seen twice.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .text import STOP, tokens


def count(texts) -> Counter:
    c: Counter = Counter()
    for t in texts:
        c.update(w for w in set(tokens(t)) if w not in STOP and len(w) > 2)
    return c


def log_odds(recent: Counter, background: Counter, prior_scale: float = 0.05,
             min_count: int = 3) -> list[tuple[str, float, int]]:
    """Return (word, z, recent_count), highest z first.

    `background` should NOT include the recent texts. The prior is the background
    distribution itself, scaled down so it acts like a few hundred pseudo-counts.
    """
    vocab = [w for w, c in recent.items() if c >= min_count]
    if not vocab:
        return []
    n_r = sum(recent.values())
    n_b = sum(background.values())
    total = Counter(background)
    total.update(recent)
    a0 = prior_scale * sum(total.values())
    out = []
    for w in vocab:
        aw = prior_scale * total[w] + 0.01
        yr, yb = recent[w], background.get(w, 0)
        lr = np.log((yr + aw) / (n_r + a0 - yr - aw))
        lb = np.log((yb + aw) / (n_b + a0 - yb - aw))
        var = 1.0 / (yr + aw) + 1.0 / (yb + aw)
        out.append((w, float((lr - lb) / np.sqrt(var)), yr))
    out.sort(key=lambda r: -r[1])
    return out


def top_terms(recent_texts, background: Counter, k: int = 8) -> list[str]:
    return [w for w, z, _ in log_odds(count(recent_texts), background)[:k] if z > 1.96]
