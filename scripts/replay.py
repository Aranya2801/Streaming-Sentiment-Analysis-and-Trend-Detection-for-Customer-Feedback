"""Replay the dataset into a running API, oldest tweet first.

    uvicorn app.server:app --port 8000          # terminal 1
    python scripts/replay.py --rate 100         # terminal 2, then open localhost:8000

A random 10% of tweets are sent with their human label (--budget), the rest
without, the same way labels would trickle in from a support team.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sentstream import data  # noqa: E402


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--rate", type=float, default=50, help="tweets per second")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--start", default="2015-02-19")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = data.load()
    df = df[df.time >= args.start]
    if args.limit:
        df = df.head(args.limit)
    rng = np.random.default_rng(0)
    batch = max(1, int(args.rate // 10))  # ~10 requests per second
    rows = df.to_dict("records")
    for i in range(0, len(rows), batch):
        items = [{"text": r["text"], "group": r["airline"], "time": str(r["time"]),
                  "label": int(r["y"]) if rng.random() < args.budget else None}
                 for r in rows[i:i + batch]]
        res = post(args.url + "/feedback/batch", items)
        for a in res["alerts"]:
            print(f'{a["time"]}  {a["group"]:15s} {a["kind"]:28s} {", ".join(a["terms"][:5])}')
        time.sleep(batch / args.rate)
    print("done,", len(rows), "tweets")


if __name__ == "__main__":
    main()
