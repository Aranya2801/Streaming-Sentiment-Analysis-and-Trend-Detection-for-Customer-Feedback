"""Loading the Twitter US Airline Sentiment data (Crowdflower, Feb 2015).

The CSV is not committed (it's CC BY-NC-SA 4.0 and 3.4 MB). Run
`python scripts/get_data.py` once and it lands in data/Tweets.csv.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .text import clean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Tweets.csv"

# sha256 of the standard 14,640-row release (same file as the Kaggle version)
SHA256 = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"

LABELS = ["negative", "neutral", "positive"]
LABEL_ID = {l: i for i, l in enumerate(LABELS)}

# "Can't Tell" is an annotator escape hatch, not an issue type.
REASONS = [
    "Customer Service Issue",
    "Late Flight",
    "Cancelled Flight",
    "Lost Luggage",
    "Bad Flight",
    "Flight Booking Problems",
    "Flight Attendant Complaints",
    "longlines",
    "Damaged Luggage",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path | str = DATA, dedupe: bool = True) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/get_data.py` first."
        )
    df = pd.read_csv(path)
    # timestamps look like "2015-02-24 11:35:52 -0800"; all rows are -0800
    df["time"] = pd.to_datetime(df["tweet_created"].str[:19])
    df["clean"] = df["text"].astype(str).map(clean)
    df["y"] = df["airline_sentiment"].map(LABEL_ID).astype(int)
    df["neg"] = (df["y"] == 0).astype(int)
    if dedupe:
        # ~200 exact duplicates (mostly retweets of the same complaint). Keep the
        # first so they can't leak between train and test in prequential runs.
        df = df.drop_duplicates("text", keep="first")
    df = df.sort_values(["time", "tweet_id"]).reset_index(drop=True)
    return df


def time_split(df: pd.DataFrame, frac: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First `frac` of the timeline for fitting, the rest for evaluation."""
    cut = int(len(df) * frac)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def class_pools(df: pd.DataFrame) -> dict[int, np.ndarray]:
    """Row indices grouped by gold label, used to build semi-synthetic streams."""
    return {k: np.flatnonzero(df["y"].to_numpy() == k) for k in range(3)}
