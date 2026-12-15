"""RQ2: which detector catches a rise in negative feedback fastest, at a fixed
false-alarm rate, and how much does an imperfect sentiment model slow it down?

Semi-synthetic setup (real tweets, controlled ground truth):
  - the evaluation pool is the later half of the timeline
  - a stream picks "negative" with probability p_t and then a random real tweet
    of that class; before the change p_t = 0.40, after it 0.40 + delta
  - the detector sees either the gold label or a model's prediction for the tweet
    it was handed, so classifier mistakes are real mistakes, not simulated noise
  - every detector's threshold is calibrated on null streams to ARL0 = 5,000
    items (≈ one false alarm per 5,000 pieces of feedback)

Same random draws for every detector and label source (common random numbers).
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import COLORS, TAB, dump, plt, save
from sentstream import data, detectors as D, models

P0 = 0.40
ARL0 = 5000
N_STREAMS = 300
BURN = D.BURN_IN
TAU = BURN + 500
HORIZON = 3000
DELTAS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]
SHAPES = ["abrupt", "gradual"]  # gradual = linear ramp over 1,000 items

df = data.load()
fit, ev = data.time_split(df, 0.5)
gold = (ev["y"].to_numpy() == 0).astype(np.int8)


def train(m):
    t, y = fit["clean"].tolist(), fit["y"].to_numpy()
    for s in range(0, len(t), 50):
        m.learn(t[s:s + 50], y[s:s + 50])
    return m


sources = {"gold": gold}
for name in ["online-sgd", "online-nb", "vader"]:
    m = train(models.build(name))
    sources[name] = (m.predict(ev["clean"].tolist()) == 0).astype(np.int8)

# Same SGD model, but the "negative" cut-off is chosen to maximise Youden's J
# (TPR - FPR) instead of taking the argmax. Chosen on a split *inside* the fit half.
a, b = data.time_split(fit, 0.7)
m = models.OnlineSGD()
for s in range(0, len(a), 50):
    m.learn(a["clean"].tolist()[s:s + 50], a["y"].to_numpy()[s:s + 50])
pb = m.predict_proba(b["clean"].tolist())[:, 0]
gb = (b["y"].to_numpy() == 0)
grid = np.linspace(0.05, 0.95, 91)
theta = float(grid[np.argmax([(pb[gb] >= g).mean() - (pb[~gb] >= g).mean() for g in grid])])
m = train(models.OnlineSGD())
sources["online-sgd-J"] = (m.predict_proba(ev["clean"].tolist())[:, 0] >= theta).astype(np.int8)
print("Youden threshold on P(negative):", theta)

conf = {}
for s, pred in sources.items():
    tpr = pred[gold == 1].mean()
    fpr = pred[gold == 0].mean()
    conf[s] = dict(tpr=float(tpr), fpr=float(fpr), J=float(tpr - fpr))
print(pd.DataFrame(conf).T.round(3))

neg_pool = np.flatnonzero(gold == 1)
oth_pool = np.flatnonzero(gold == 0)


def draw(p, n, seed):
    """Tweet indices for n streams whose negative probability follows p (len T)."""
    rng = np.random.default_rng(seed)
    T = len(p)
    is_neg = rng.random((n, T)) < p[None, :]
    idx = np.where(is_neg, rng.choice(neg_pool, (n, T)), rng.choice(oth_pool, (n, T)))
    return idx


def profile(delta, shape, T):
    p = np.full(T, P0)
    if shape == "abrupt":
        p[TAU:] += delta
    else:
        ramp = np.clip((np.arange(T) - TAU) / 1000.0, 0, 1)
        p += delta * ramp
    return p


def job(src):
    lab = sources[src]
    out = []
    null_idx = draw(np.full(BURN + 4 * ARL0, P0), N_STREAMS, seed=1)
    Xn = lab[null_idx].astype(float)
    p0_hat = float(Xn[:, :BURN].mean())  # "reference period" estimate
    thresholds = {}
    for det in D.ALL:
        S = D.build(det, p0_hat, N_STREAMS).path(Xn)
        thresholds[det] = D.calibrate(S, ARL0)
    del Xn
    for shape in SHAPES:
        for di, delta in enumerate(DELTAS):
            idx = draw(profile(delta, shape, TAU + HORIZON), N_STREAMS, seed=100 + di)
            X = lab[idx].astype(float)
            for det in D.ALL:
                S = D.build(det, p0_hat, N_STREAMS).path(X)
                T1 = D.first_passage(S, thresholds[det])
                ok = T1 >= TAU
                d = T1[ok] - TAU
                found = d < HORIZON
                out.append(dict(source=src, change=shape, delta=delta,
                                delta_eff=delta * conf[src]["J"], detector=det,
                                h=thresholds[det], p0_hat=p0_hat,
                                false_alarm_before=1 - ok.mean(),
                                detect_rate=found.mean(),
                                median_delay=float(np.median(np.where(found, d, HORIZON))),
                                mean_delay_found=float(d[found].mean()) if found.any() else np.nan))
        print(src, shape, "done", flush=True)
    return out


def plot():
    import json

    res = pd.read_csv(TAB / "change_detection.csv")
    conf = json.load(open(TAB.parent / "change_detection.json"))["confusion"]
    srcs = list(conf)

    g = res[(res.source == "gold") & (res.change == "abrupt")]
    print(g.pivot(index="delta", columns="detector", values="median_delay").round(0))

    # Fig 1: delay vs delta, gold labels, all detectors
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, shape in zip(axes, SHAPES):
        g = res[(res.source == "gold") & (res.change == shape)]
        for det in D.ALL:
            r = g[g.detector == det]
            ax.plot(r.delta, r.median_delay, marker="o", ms=3, label=det, color=COLORS[det])
        ax.set_yscale("log")
        ax.set_xlabel("rise in negative share (δ)")
        ax.set_title(f"{shape} change, gold labels", fontsize=10)
    axes[0].set_ylabel("median detection delay (items)")
    axes[1].legend(fontsize=8)
    save(fig, "detector_delay")

    # Fig 2: CUSUM with different label sources, raw delta vs effective delta
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    g = res[(res.change == "abrupt") & (res.detector == "cusum")]
    for src in srcs:
        r = g[g.source == src]
        lab = f"{src} (J={conf[src]['J']:.2f})"
        axes[0].plot(r.delta, r.median_delay, marker="o", ms=3, label=lab, color=COLORS[src])
        axes[1].plot(r.delta_eff, r.median_delay, marker="o", ms=3, label=lab, color=COLORS[src])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("true rise δ")
    axes[1].set_xlabel("effective rise J·δ")
    axes[0].set_ylabel("CUSUM median delay (items)")
    axes[1].legend(fontsize=8)
    save(fig, "label_noise_collapse")


if __name__ == "__main__":
    import sys

    if "--plot-only" not in sys.argv:
        with Pool(2) as pool:  # one process per label source
            parts = pool.map(job, list(sources))
        res = pd.DataFrame([r for p in parts for r in p])
        res.to_csv(TAB / "change_detection.csv", index=False)
        dump({"confusion": conf, "youden_threshold": theta, "p0": P0, "arl0": ARL0, "tau": TAU,
              "burn_in": BURN, "n_streams": N_STREAMS}, "change_detection")
    plot()
