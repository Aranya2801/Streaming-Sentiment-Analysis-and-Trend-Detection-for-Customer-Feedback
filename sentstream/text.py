"""Tweet/feedback text cleanup.

Kept deliberately simple. Customer tweets are short and noisy, and most of the
useful signal survives a lowercase + placeholder pass. I tried stemming early on
and it made no measurable difference with hashed features, so it's gone.
"""

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_NUM = re.compile(r"\b\d+([.:]\d+)?\b")
_REPEAT = re.compile(r"(.)\1{2,}")  # "soooo" -> "soo"
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z][a-z']+|[!?]|:\)|:\(|<3")


def clean(text: str) -> str:
    t = text.lower()
    t = _URL.sub(" URL ", t)
    # The airline handle at the start is in almost every tweet and leaks the
    # airline, not the sentiment. Other mentions are just noise.
    t = _MENTION.sub(" ", t)
    t = _NUM.sub(" NUM ", t)
    t = _REPEAT.sub(r"\1\1", t)
    t = t.replace("&amp;", "&")
    return _SPACE.sub(" ", t).strip()


def tokens(text: str) -> list[str]:
    """Tokens for the burst detector. Expects text already passed through clean()."""
    return _TOKEN.findall(text.lower())


# Small stoplist for burst detection only. The classifiers see everything.
STOP = set(
    """a an the and or but if to of in on at for from by with is are was were be been
    it its this that these those i me my we our you your he she they them their
    do does did done have has had not no so just get got can will would could
    am pm url num what when where why how who all any some more most very too
    there here than then out up down about into over again only also as""".split()
)
