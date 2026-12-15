import numpy as np

from sentstream import bursts, issues, models, prequential
from sentstream.data import REASONS
from sentstream.text import clean, tokens


def test_clean():
    t = clean("@united   Flight 1234 was CANCELLED!!! soooo bad http://t.co/abc &amp; more")
    assert "@united" not in t
    assert "URL" in t and "NUM" in t
    assert "soo " in t
    assert "cancelled" in t
    assert tokens("great :) but late!") == ["great", ":)", "but", "late", "!"]


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    words = {0: "awful terrible delayed rude", 1: "flight tomorrow question gate",
             2: "thanks great awesome love"}
    y = rng.integers(0, 3, n)
    t = [" ".join(rng.choice(words[k].split(), 3)) + " flight" for k in y]
    return t, y


def test_online_sgd_learns():
    t, y = toy()
    m = models.OnlineSGD()
    m.learn(t[:400], y[:400])
    assert (m.predict(t[400:]) == y[400:]).mean() > 0.9


def test_batch_and_nb_learn():
    t, y = toy()
    for m in [models.PeriodicBatch(every=100), models.OnlineNB()]:
        for s in range(0, 400, 50):
            m.learn(t[s:s + 50], y[s:s + 50])
        assert (m.predict(t[400:]) == y[400:]).mean() > 0.9


class Spy:
    """Records the order of calls so we can check test-then-train."""

    def __init__(self):
        self.trained_on = set()
        self.violations = 0

    def predict(self, texts):
        self.violations += sum(t in self.trained_on for t in texts)
        return np.zeros(len(texts), dtype=int)

    def learn(self, texts, y):
        self.trained_on.update(texts)


def test_prequential_never_scores_seen_items():
    t = [f"doc {i}" for i in range(500)]
    y = np.zeros(500, dtype=int)
    spy = Spy()
    prequential.run(spy, t, y, batch=25, delay=3)
    assert spy.violations == 0


def test_prequential_budget():
    t, y = toy(2000)
    r = prequential.run(models.OnlineSGD(), t, y, budget=0.1, seed=1)
    assert 120 < r.labelled < 280


def test_burst_terms_find_injected_word():
    rng = np.random.default_rng(0)
    vocab = "flight service seat bag gate crew delay help".split()
    bg = [" ".join(rng.choice(vocab, 5)) for _ in range(800)]
    recent = [" ".join(rng.choice(vocab, 4)) + " snowstorm" for _ in range(60)]
    top = bursts.top_terms(recent, bursts.count(bg))
    assert top and top[0] == "snowstorm"


def test_issue_rules():
    assert REASONS[issues.rule_issue("my flight was Cancelled Flightled again")] == "Cancelled Flight"
    assert REASONS[issues.rule_issue("where is my bag?? lost at baggage claim")] == "Lost Luggage"
    assert REASONS[issues.rule_issue("2 hour delay and nobody tells us anything")] == "Late Flight"
    assert REASONS[issues.rule_issue("on hold for 3 hours with customer service")] in (
        "Customer Service Issue", "Late Flight")
