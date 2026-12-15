"""Change detectors for a 0/1 stream ("was this piece of feedback negative?").

Every detector here is one-sided: it looks for the negative share going *up*,
which is the case anyone actually gets paged for. Each one turns the stream into
a statistic s_t and raises an alarm when s_t > h.

They are written to run many independent streams at once: `update` takes a
vector with one value per stream and returns one statistic per stream. That is
what makes the calibration in experiments/ cheap (thousands of null streams in a
few seconds), and the live service just uses a batch of one.

The threshold h is NOT set by hand anywhere in the experiments. It is calibrated
so every detector has the same false-alarm rate, otherwise comparing delays is
meaningless (any detector looks fast if you let it cry wolf).
"""

from __future__ import annotations

import numpy as np


class Detector:
    name = "base"

    def __init__(self, n: int = 1):
        self.n = n
        self.t = 0

    def update(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def path(self, X: np.ndarray) -> np.ndarray:
        """Statistic for a whole (n_streams, T) matrix, no resets."""
        X = np.asarray(X, dtype=float)
        S = np.empty_like(X)
        for t in range(X.shape[1]):
            S[:, t] = self.update(X[:, t])
        return S


class CUSUM(Detector):
    """Bernoulli CUSUM (Page 1954) tuned for a shift from p0 to p0 + delta
    (or p0 * ratio).

    Needs a baseline p0. In practice that comes from a reference week.
    """

    name = "cusum"

    def __init__(self, p0, delta: float = 0.10, ratio: float | None = None, n: int = 1):
        super().__init__(n)
        # p0 may be an array (one baseline per stream). For rare issues an
        # absolute delta makes no sense, so `ratio` designs for p1 = ratio * p0.
        p0 = np.asarray(p0, dtype=float)
        p1 = np.minimum(p0 * ratio if ratio else p0 + delta, 0.999)
        self.up = np.log(p1 / p0)
        self.down = np.log((1 - p1) / (1 - p0))
        self.s = np.zeros(n)

    def update(self, x):
        self.s = np.maximum(0.0, self.s + np.where(x > 0.5, self.up, self.down))
        self.t += 1
        return self.s


class EWMA(Detector):
    """EWMA control chart (Roberts 1959). Statistic is in units of the
    asymptotic standard deviation of the smoothed rate."""

    name = "ewma"

    def __init__(self, p0: float, lam: float = 0.02, n: int = 1):
        super().__init__(n)
        self.p0, self.lam = p0, lam
        self.z = np.full(n, p0)
        self.sd = np.sqrt(p0 * (1 - p0) * lam / (2 - lam))

    def update(self, x):
        self.z = self.lam * x + (1 - self.lam) * self.z
        self.t += 1
        return (self.z - self.p0) / self.sd


class PageHinkley(Detector):
    """Page-Hinkley test against the running mean. No baseline needed."""

    name = "page-hinkley"

    def __init__(self, delta: float = 0.01, n: int = 1):
        super().__init__(n)
        self.delta = delta
        self.mean = np.zeros(n)
        self.m = np.zeros(n)
        self.mmin = np.zeros(n)

    def update(self, x):
        self.t += 1
        self.mean += (x - self.mean) / self.t
        self.m += x - self.mean - self.delta
        self.mmin = np.minimum(self.mmin, self.m)
        return self.m - self.mmin


class RollingZ(Detector):
    """The dashboard approach: compare the last `recent` items with the `ref`
    items before them using a two-proportion z statistic."""

    name = "rolling-z"

    def __init__(self, recent: int = 200, ref: int = 1000, n: int = 1):
        super().__init__(n)
        self.r, self.R = recent, ref
        self.buf = np.zeros((n, recent + ref))
        self.cap = recent + ref

    def update(self, x):
        self.buf[:, self.t % self.cap] = x
        self.t += 1
        if self.t < self.cap:
            return np.zeros(self.n)
        idx = (self.t - 1 - np.arange(self.cap)) % self.cap  # newest first
        b = self.buf[:, idx]
        a = b[:, : self.r].mean(1)
        c = b[:, self.r :].mean(1)
        p = (a * self.r + c * self.R) / self.cap
        se = np.sqrt(np.clip(p * (1 - p), 1e-6, None) * (1 / self.r + 1 / self.R))
        return (a - c) / se


class WindowScan(Detector):
    """ADWIN-style detector: keep the last `window` items and test every split
    point for "recent part has a higher mean than the old part". Like ADWIN it
    only checks every `clock` items. Unlike ADWIN it uses a z-score rather than
    the Hoeffding bound, so the threshold can be calibrated like the others.
    """

    name = "window-scan"

    def __init__(self, window: int = 1500, min_side: int = 50, step: int = 25,
                 clock: int = 10, n: int = 1):
        super().__init__(n)
        self.W, self.min_side, self.step, self.clock = window, min_side, step, clock
        self.buf = np.zeros((n, window))
        self.last = np.zeros(n)

    def update(self, x):
        self.buf[:, self.t % self.W] = x
        self.t += 1
        L = min(self.t, self.W)
        if self.t % self.clock or L < 2 * self.min_side:
            return self.last
        idx = (self.t - L + np.arange(L)) % self.W  # oldest first
        b = self.buf[:, idx]
        cs = np.cumsum(b, axis=1)
        cuts = np.arange(self.min_side, L - self.min_side + 1, self.step)
        n0 = cuts.astype(float)
        n1 = L - n0
        m0 = cs[:, cuts - 1] / n0
        m1 = (cs[:, -1:] - cs[:, cuts - 1]) / n1
        p = cs[:, -1:] / L
        se = np.sqrt(np.clip(p * (1 - p), 1e-6, None) * (1 / n0 + 1 / n1))
        self.last = ((m1 - m0) / se).max(1)
        return self.last


class BOCPD(Detector):
    """Bayesian online change-point detection (Adams & MacKay 2007) with a
    Beta-Bernoulli model. The statistic is the posterior probability that the
    current run started within the last `short` items AND the recent rate is
    above the baseline (so it stays one-sided like the rest).
    """

    name = "bocpd"

    def __init__(self, p0: float, hazard: float = 1 / 2000, prior_strength: float = 20.0,
                 max_run: int = 500, short: int = 300, n: int = 1):
        super().__init__(n)
        self.H, self.R, self.short, self.p0 = hazard, max_run, short, p0
        self.a0 = p0 * prior_strength
        self.b0 = (1 - p0) * prior_strength
        # Fixed-size arrays indexed by run length; entries past t are just zero
        # probability. Run lengths beyond max_run get folded into the last slot,
        # which is fine because we only ever look at the short ones.
        self.post = np.zeros((n, max_run))
        self.post[:, 0] = 1.0
        self.k1 = np.zeros((n, max_run))  # negatives seen in each candidate run
        self.k0 = np.zeros((n, max_run))  # non-negatives

    def update(self, x):
        x = np.asarray(x, dtype=float)[:, None]
        a = self.a0 + self.k1
        b = self.b0 + self.k0
        like = np.where(x > 0.5, a, b) / (a + b)
        joint = self.post * like
        cp = joint.sum(1) * self.H
        grow = joint * (1 - self.H)
        post = np.empty_like(grow)
        post[:, 0] = cp
        post[:, 1:] = grow[:, :-1]
        post[:, -1] += grow[:, -1]
        post /= post.sum(1, keepdims=True)
        self.post = post

        k1 = np.empty_like(self.k1)
        k0 = np.empty_like(self.k0)
        k1[:, 0] = 0
        k0[:, 0] = 0
        k1[:, 1:] = self.k1[:, :-1] + x
        k0[:, 1:] = self.k0[:, :-1] + (1 - x)
        self.k1, self.k0 = k1, k0
        self.t += 1

        s = self.short
        mean = (self.a0 + k1[:, :s]) / (self.a0 + self.b0 + k1[:, :s] + k0[:, :s])
        # posterior mass on "the current run is short and its rate is above baseline"
        return (post[:, :s] * (mean > self.p0)).sum(1)


def build(name: str, p0: float, n: int = 1) -> Detector:
    if name == "cusum":
        return CUSUM(p0, n=n)
    if name == "ewma":
        return EWMA(p0, n=n)
    if name == "page-hinkley":
        return PageHinkley(n=n)
    if name == "rolling-z":
        return RollingZ(n=n)
    if name == "window-scan":
        return WindowScan(n=n)
    if name == "bocpd":
        return BOCPD(p0, n=n)
    raise KeyError(name)


ALL = ["cusum", "ewma", "page-hinkley", "rolling-z", "window-scan", "bocpd"]


# Every detector gets the same warm-up before alarms count. Rolling-z can't say
# anything until its two windows are full (1,200 items), and the others would
# otherwise be judged on their cold start.
BURN_IN = 1500


def first_passage(S: np.ndarray, h: float, burn_in: int = BURN_IN) -> np.ndarray:
    """Index (counted from the start of the stream) of the first time each row of
    S exceeds h after the burn-in, or S.shape[1] if it never does."""
    hit = S[:, burn_in:] > h
    out = hit.argmax(1) + burn_in
    out[~hit.any(1)] = S.shape[1]
    return out


def calibrate(S_null: np.ndarray, arl0: float, burn_in: int = BURN_IN, iters: int = 60) -> float:
    """Pick h so the average run length to the first false alarm on null streams
    (measured from the end of burn-in) is `arl0`. Streams that never alarm count
    as censored at their length, so keep null streams a few times longer than
    arl0."""
    S = S_null[:, burn_in:]
    lo, hi = float(S.min()) - 1e-9, float(S.max()) + 1e-9
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        arl = first_passage(S, mid, burn_in=0).mean()
        if arl < arl0:
            lo = mid
        else:
            hi = mid
    return hi


def calibrate_long(make_detector, sample, n: int, total: int, arl0: float,
                   chunk: int = 5000, burn_in: int = 0, iters: int = 50) -> float:
    """Same as `calibrate`, for ARL0s too long to hold every null path in memory.

    `sample(rng, n, length)` returns a (n, length) 0/1 chunk. Only the times at
    which each stream's running maximum increases are kept; the first passage
    over any h is then the first such record above h.
    """
    rng = np.random.default_rng(12345)
    det = make_detector(n)
    best = np.full(n, -np.inf)
    rec_t: list[list[int]] = [[] for _ in range(n)]
    rec_v: list[list[float]] = [[] for _ in range(n)]
    t = 0
    while t < total:
        X = sample(rng, n, min(chunk, total - t))
        S = det.path(X)
        if t + S.shape[1] <= burn_in:
            t += S.shape[1]
            continue
        if t < burn_in:
            S = S.copy()
            S[:, : burn_in - t] = -np.inf
        M = np.maximum.accumulate(np.concatenate([best[:, None], S], axis=1), axis=1)
        new = S > M[:, :-1]
        for i, j in zip(*np.nonzero(new)):
            rec_t[i].append(t + j)
            rec_v[i].append(S[i, j])
        best = M[:, -1]
        t += S.shape[1]
    rec_t = [np.array(r) for r in rec_t]
    rec_v = [np.array(r) for r in rec_v]

    def arl(h):
        out = np.empty(n)
        for i in range(n):
            k = np.searchsorted(rec_v[i], h, side="right")
            out[i] = (rec_t[i][k] if k < len(rec_t[i]) else total) - burn_in
        return out.mean()

    lo = min((v.min() for v in rec_v if len(v)), default=0.0) - 1e-9
    hi = max((v.max() for v in rec_v if len(v)), default=1.0) + 1e-9
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if arl(mid) < arl0:
            lo = mid
        else:
            hi = mid
    return hi
