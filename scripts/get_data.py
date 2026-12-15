"""Download the Twitter US Airline Sentiment CSV into data/Tweets.csv.

The original release is Crowdflower's "Data for Everyone" set (also on Kaggle as
crowdflower/twitter-airline-sentiment). Kaggle needs a login, so this pulls one
of the many GitHub copies and checks it against the known sha256. If the mirror
ever disappears, download Tweets.csv from Kaggle by hand and drop it in data/.
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sentstream.data import DATA, SHA256, sha256  # noqa: E402

MIRRORS = [
    "https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
    "https://raw.githubusercontent.com/ruchitgandhi/Twitter-Airline-Sentiment-Analysis/master/Tweets.csv",
    "https://raw.githubusercontent.com/DavidZhaoL/Twitter-airline-sentiment-analysis/master/Tweets.csv",
]


def main():
    DATA.parent.mkdir(exist_ok=True)
    if DATA.exists() and sha256(DATA) == SHA256:
        print(f"{DATA} already there, checksum ok")
        return
    for url in MIRRORS:
        try:
            print("trying", url)
            urllib.request.urlretrieve(url, DATA)
        except Exception as e:  # noqa: BLE001
            print("  failed:", e)
            continue
        if sha256(DATA) == SHA256:
            print("ok ->", DATA)
            return
        print("  checksum mismatch, trying next mirror")
    DATA.unlink(missing_ok=True)
    sys.exit("Could not get a verified copy. Download Tweets.csv from Kaggle into data/.")


if __name__ == "__main__":
    main()
