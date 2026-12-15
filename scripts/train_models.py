"""Train the sentiment and issue models the API starts from.

Only Feb 17-18 is used, so replaying Feb 19 onwards through the API
(scripts/replay.py) shows the models on tweets they haven't seen.

    python scripts/train_models.py            # writes models/models.pkl
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentstream import data, issues, models  # noqa: E402

OUT = ROOT / "models" / "models.pkl"


def main(cutoff: str = "2015-02-19"):
    df = data.load()
    hist = df[df.time < cutoff]
    sent = models.OnlineSGD()
    t, y = hist["clean"].tolist(), hist["y"].to_numpy()
    for s in range(0, len(t), 50):
        sent.learn(t[s:s + 50], y[s:s + 50])
    neg = hist[hist.negativereason.isin(data.REASONS)]
    iss = issues.train_classifier(neg["clean"].tolist(),
                                  neg["negativereason"].map(data.REASONS.index).to_numpy())
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump({"sentiment": sent, "issues": iss, "issue_names": data.REASONS,
                     "trained_until": cutoff, "n": len(hist)}, f)
    print(f"trained on {len(hist)} tweets before {cutoff} -> {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
