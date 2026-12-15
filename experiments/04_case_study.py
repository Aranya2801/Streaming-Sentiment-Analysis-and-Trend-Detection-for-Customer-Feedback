"""Replay of the real timeline (Feb 17-24, 2015) through the full monitor.

  - Feb 17-18 is the "history": it trains the issue classifier and warms up the
    sentiment model. Nothing from those days is scored.
  - From Feb 19 on, tweets go through `Monitor` one at a time, grouped by airline.
    A random 10% come with their human sentiment label (the rest never do).
  - Alerts, their timestamps and the explaining terms are written to
    results/tables/case_study_alerts.csv.

There is no ground truth for "real incidents" here, so this is a qualitative
check, not a benchmark. The quantitative results are in 02 and 03.
"""

import numpy as np
import pandas as pd

from common import TAB, dump, plt, save
from sentstream import data, issues, models
from sentstream.monitor import Monitor

BUDGET = 0.10
rng = np.random.default_rng(0)

df = data.load()
hist = df[df.time < "2015-02-19"]
live = df[df.time >= "2015-02-19"].reset_index(drop=True)
print(f"history {len(hist)} tweets, live {len(live)} tweets")

neg_hist = hist[hist.negativereason.isin(data.REASONS)]
issue_model = issues.train_classifier(neg_hist["clean"].tolist(),
                                      neg_hist["negativereason"].map(data.REASONS.index).to_numpy())
sent = models.OnlineSGD()
t, y = hist["clean"].tolist(), hist["y"].to_numpy()
for s in range(0, len(t), 50):
    sent.learn(t[s:s + 50], y[s:s + 50])

mon = Monitor(sent, issues=issue_model, issue_names=data.REASONS, arl0=2000, baseline_n=300)

preds, iss = [], []
for i, r in enumerate(live.itertuples()):
    label = int(r.y) if rng.random() < BUDGET else None
    out = mon.process(r.text, time=r.time, group=r.airline, label=label)
    preds.append(out["sentiment"])
    iss.append(out["issue"])
    for a in out["alerts"]:
        print(f'{a["time"]}  {a["group"]:15s} {a["kind"]:28s} '
              f'{a["baseline"]:.2f} -> {a["recent"]:.2f}  {", ".join(a["terms"][:6])}')

live["pred_neg"] = (np.array(preds) == 0).astype(int)
live["pred_issue"] = iss
alerts = pd.DataFrame([a.as_dict() for a in mon.alerts])
alerts["terms"] = alerts["terms"].map(lambda ts: " ".join(ts))
alerts.to_csv(TAB / "case_study_alerts.csv", index=False)

hourly = (live.set_index("time").groupby("airline")
              .resample("3h")[["pred_neg", "neg"]].mean().reset_index())
vol = live.set_index("time").groupby("airline")["neg"].resample("3h").size().rename("n").reset_index()
hourly = hourly.merge(vol, on=["airline", "time"])
dump({"budget": BUDGET, "n_live": len(live), "n_alerts": len(alerts),
      "pred_vs_gold_hourly_corr": float(hourly[hourly.n >= 20][["pred_neg", "neg"]]
                                        .corr().iloc[0, 1])}, "case_study")

airlines = ["United", "US Airways", "American", "Southwest", "Delta", "Virgin America"]
fig, axes = plt.subplots(len(airlines), 1, figsize=(8, 9), sharex=True)
for ax, al in zip(axes, airlines):
    h = hourly[(hourly.airline == al) & (hourly.n >= 10)]
    ax.plot(h.time, h.neg, color="#000000", lw=1, label="gold negative share")
    ax.plot(h.time, h.pred_neg, color="#1f77b4", lw=1.2, label="predicted")
    a = alerts[alerts.group == al]
    for _, row in a.iterrows():
        tt = pd.Timestamp(row["time"])
        col = "#d62728" if row["kind"] == "negative-share" else "#ff7f0e"
        ax.axvline(tt, color=col, lw=0.9, alpha=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel(al, fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(h.time, h.n, width=0.1, color="#cccccc", alpha=0.5)
    ax2.set_yticks([])
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
axes[0].legend(fontsize=7, loc="lower left", ncol=2)
axes[0].set_title("3-hour negative share per airline; red = sentiment alert, "
                  "orange = issue alert; grey bars = volume", fontsize=9)
fig.autofmt_xdate()
save(fig, "case_study_timeline")
