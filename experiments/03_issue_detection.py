"""RQ3: can the stream tell *what* went wrong, not just that sentiment dropped?

Stream of negative tweets (later half of the timeline). Before the change the
issue mix is the natural one; at the change point one issue's share is multiplied
by `factor` (the rest shrink proportionally). Nine CUSUMs, one per issue, each
calibrated so the whole bank gives about one false alarm per 5,000 complaints.

Issue labels come from: the annotators (gold), the learned classifier, or the
keyword rules. Reported per target issue: detection rate within 2,000
complaints, median delay, and how often a *different* issue alarms first.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import TAB, dump, plt, save
from sentstream import data, detectors as D, issues

SYSTEM_ARL0 = 5000
K = len(data.REASONS)
ARL0 = SYSTEM_ARL0 * K
N = 200
BURN = 500
TAU = BURN + 500
HORIZON = 2000
FACTORS = [1.5, 2.0, 3.0]

df = data.load()
df = df[df["negativereason"].isin(data.REASONS)].copy()
df["r"] = df["negativereason"].map(data.REASONS.index)
fit, ev = data.time_split(df, 0.5)

clf = issues.train_classifier(fit["clean"].tolist(), fit["r"].to_numpy())

gold = ev["r"].to_numpy()
labels = {
    "gold": gold,
    "classifier": clf.predict(ev["clean"].tolist()),
    "keywords": issues.rule_issues(ev["text"].tolist()),
}
quality = {k: dict(acc=accuracy_score(gold, v), macro_f1=f1_score(gold, v, average="macro"))
           for k, v in labels.items() if k != "gold"}
print(pd.DataFrame(quality).round(3))

# per-issue Youden J of each labelling source (what RQ2 says should matter)
per_issue_J = {src: {data.REASONS[k]: float((v[gold == k] == k).mean() - (v[gold != k] == k).mean())
                     for k in range(K)}
               for src, v in labels.items() if src != "gold"}
print(pd.DataFrame(per_issue_J).round(2))

share = np.bincount(gold, minlength=K) / len(gold)
pools = [np.flatnonzero(gold == k) for k in range(K)]


def mix(target, factor):
    q = share.copy()
    q[target] = min(share[target] * factor, 0.9)
    rest = [k for k in range(K) if k != target]
    q[rest] *= (1 - q[target]) / share[rest].sum()
    return q


def draw(probs_before, probs_after, n, T, rng):
    """Indices into ev for n streams of length T with a mix change at TAU."""
    z = np.empty((n, T), dtype=int)
    for sl, q in [(slice(0, TAU), probs_before), (slice(TAU, T), probs_after)]:
        L = len(range(*sl.indices(T)))
        reason = rng.choice(K, size=(n, L), p=q)
        idx = np.empty_like(reason)
        for k in range(K):
            m = reason == k
            idx[m] = rng.choice(pools[k], m.sum())
        z[:, sl] = idx
    return z


rows = []
for src, lab in labels.items():
    # baselines and thresholds come from the natural mix, observed through this source
    p0 = np.array([(lab == k).mean() for k in range(K)])
    p0 = np.clip(p0, 1e-3, None)

    hs = []
    for k in range(K):
        def sample_k(rng, n, L, k=k, lab=lab):
            # natural mix == uniform draw from the pool of negative tweets
            return (lab[rng.integers(0, len(lab), size=(n, L))] == k).astype(float)
        hs.append(D.calibrate_long(lambda n, k=k: D.CUSUM(p0[k], ratio=2.0, n=n), sample_k,
                                   n=N, total=BURN + 3 * ARL0, arl0=ARL0, burn_in=BURN))
    hs = np.array(hs)
    print(src, "thresholds", hs.round(2))

    for target in range(K):
        for fi, factor in enumerate(FACTORS):
            rng = np.random.default_rng(1000 * target + fi)
            idx = draw(share, mix(target, factor), N, TAU + HORIZON, rng)
            L = lab[idx]
            first = np.full((N, K), TAU + HORIZON)
            for k in range(K):
                S = D.CUSUM(p0[k], ratio=2.0, n=N).path((L == k).astype(float))
                first[:, k] = D.first_passage(S, hs[k], burn_in=BURN)
            any_first = first.min(1)
            clean = any_first >= TAU  # no alarm of any kind before the change
            d = first[clean, target] - TAU
            found = d < HORIZON
            wrong_first = (first[clean].argmin(1) != target) & (any_first[clean] < TAU + HORIZON)
            rows.append(dict(source=src, issue=data.REASONS[target], factor=factor,
                             base_share=share[target], false_alarm_before=1 - clean.mean(),
                             detect_rate=found.mean(),
                             median_delay=float(np.median(np.where(found, d, HORIZON))),
                             wrong_issue_first=wrong_first.mean()))
    print(src, "done", flush=True)

res = pd.DataFrame(rows)
res.to_csv(TAB / "issue_detection.csv", index=False)
dump({"label_quality": quality, "per_issue_J": per_issue_J, "base_share": dict(zip(data.REASONS, share.round(4))),
      "system_arl0": SYSTEM_ARL0}, "issue_detection")

agg = res.groupby(["source", "factor"])[["detect_rate", "median_delay", "wrong_issue_first",
                                          "false_alarm_before"]].mean().round(3)
print(agg)
agg.reset_index().to_csv(TAB / "issue_detection_summary.csv", index=False)

f2 = res[res.factor == 2.0].pivot(index="issue", columns="source", values="median_delay")
f2 = f2.loc[res[res.factor == 2.0].drop_duplicates("issue").sort_values("base_share",
                                                                         ascending=False).issue]
print(f2)

fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(f2))
w = 0.27
for i, (src, c) in enumerate([("gold", "#000000"), ("classifier", "#1f77b4"),
                              ("keywords", "#ff7f0e")]):
    ax.bar(x + (i - 1) * w, f2[src], w, label=src, color=c)
ax.set_xticks(x)
ax.set_xticklabels([s.replace(" ", "\n", 1) for s in f2.index], fontsize=7.5)
ax.set_ylabel("median delay (complaints)\n2,000 = missed")
ax.set_title("issue share doubles; one CUSUM per issue", fontsize=10)
ax.legend(fontsize=8)
save(fig, "issue_delay")
