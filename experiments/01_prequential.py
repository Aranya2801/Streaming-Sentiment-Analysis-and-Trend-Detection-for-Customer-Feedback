"""RQ1: how good can a sentiment model inside the stream be, and what does it
need from humans?

Replays all 14.4k tweets in time order (test-then-train, batches of 50) for:
  - every model with full labels
  - a "frozen" model trained on the first 1,000 tweets and never touched again
  - online-sgd and batch-retrain at label budgets 20% / 5% / 1%, three seeds
  - online-sgd with labels arriving 1,000 items late

Hyperparameters were picked on the first 4,000 tweets only (see notes in README).
"""

import time

import numpy as np
import pandas as pd

from common import COLORS, TAB, dump, plt, save
from sentstream import data, models, prequential

df = data.load()
T, Y = df["clean"].tolist(), df["y"].to_numpy()
print(f"{len(df)} tweets, {df.time.min()} -> {df.time.max()}")

rows, curves = [], {}

# 1) full-label comparison
for name in ["vader", "online-nb", "online-pa", "online-sgd", "batch-retrain"]:
    r = prequential.run(models.build(name), T, Y)
    rows.append(dict(model=name, budget=1.0, delay=0, seed=0, macro_f1=r.macro_f1,
                     accuracy=r.accuracy, labels=r.labelled, seconds=r.seconds))
    curves[name] = r.rolling()
    print(f"{name:14s} F1={r.macro_f1:.3f} acc={r.accuracy:.3f} {r.seconds:.1f}s")

# 2) frozen after 1,000 tweets (scored on the rest, like everyone else's curve)
frozen = models.PeriodicBatch(every=10**9)
r = prequential.run(frozen, T[1000:], Y[1000:], budget=0.0, warmup=(T[:1000], Y[:1000]))
online_tail = prequential.run(models.OnlineSGD(), T, Y)
tail = slice(1000, None)
from sklearn.metrics import f1_score  # noqa: E402

rows.append(dict(model="frozen", budget=0.0, delay=0, seed=0, macro_f1=r.macro_f1,
                 accuracy=r.accuracy, labels=1000, seconds=r.seconds))
xs, fs = r.rolling()
curves["frozen"] = (xs + 1000, fs)
frozen_vs_online = {
    "frozen_f1_after_1000": r.macro_f1,
    "online_sgd_f1_after_1000": f1_score(Y[tail], online_tail.pred[tail], average="macro"),
}
print(frozen_vs_online)

# 3) label budgets
for budget in [0.2, 0.05, 0.01]:
    for seed in range(3):
        for name in ["online-sgd", "batch-retrain"]:
            kw = {"every": max(20, int(1000 * budget))} if name == "batch-retrain" else {}
            r = prequential.run(models.build(name, **kw), T, Y, budget=budget, seed=seed)
            rows.append(dict(model=name, budget=budget, delay=0, seed=seed, macro_f1=r.macro_f1,
                             accuracy=r.accuracy, labels=r.labelled, seconds=r.seconds))
    print("budget", budget, "done")

# 4) delayed labels
for delay_batches in [20, 60]:
    for budget in [1.0, 0.05]:
        r = prequential.run(models.OnlineSGD(), T, Y, budget=budget, delay=delay_batches)
        rows.append(dict(model="online-sgd", budget=budget, delay=delay_batches * 50, seed=0,
                         macro_f1=r.macro_f1, accuracy=r.accuracy, labels=r.labelled,
                         seconds=r.seconds))

res = pd.DataFrame(rows)
res.to_csv(TAB / "prequential.csv", index=False)

summary = (res.groupby(["model", "budget", "delay"])
              .agg(macro_f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                   accuracy=("accuracy", "mean"), labels=("labels", "mean"),
                   seconds=("seconds", "mean"))
              .reset_index().round(4))
summary.to_csv(TAB / "prequential_summary.csv", index=False)
print(summary.to_string(index=False))

# throughput, single core, predict+learn
t0 = time.perf_counter()
prequential.run(models.OnlineSGD(), T, Y, batch=50)
per_item_ms = 1000 * (time.perf_counter() - t0) / len(T)
dump({**frozen_vs_online, "online_sgd_ms_per_item": per_item_ms, "n": len(T)}, "prequential")

# ---- figures ----
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for name in ["online-sgd", "batch-retrain", "online-pa", "online-nb", "vader", "frozen"]:
    xs, fs = curves[name]
    ax.plot(xs, fs, label=name, color=COLORS[name], lw=1.6 if name == "online-sgd" else 1.1)
ax.set_xlabel("tweets seen (time order)")
ax.set_ylabel("macro-F1, last 1,000 tweets")
ax.set_ylim(0.3, 0.85)
ax.legend(ncol=3, fontsize=8, loc="lower right")
save(fig, "prequential_rolling_f1")

fig, ax = plt.subplots(figsize=(5, 3.4))
b = res[(res.delay == 0) & res.model.isin(["online-sgd", "batch-retrain"])]
for name in ["online-sgd", "batch-retrain"]:
    g = b[b.model == name].groupby("budget").macro_f1.agg(["mean", "std"]).reset_index()
    ax.errorbar(g["budget"] * 100, g["mean"], yerr=g["std"].fillna(0), marker="o",
                capsize=3, label=name, color=COLORS[name])
vader = res[res.model == "vader"].macro_f1.iloc[0]
ax.axhline(vader, ls="--", color=COLORS["vader"], label="vader (no labels)")
ax.set_xscale("log")
ax.set_xticks([1, 5, 20, 100])
ax.set_xticklabels(["1%", "5%", "20%", "100%"])
ax.set_xlabel("share of tweets that get a human label")
ax.set_ylabel("prequential macro-F1")
ax.legend(fontsize=8)
save(fig, "label_budget")
