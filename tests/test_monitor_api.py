import os

import numpy as np

from sentstream.monitor import Monitor


class KeywordModel:
    """Stand-in sentiment model: 'bad' means negative."""

    def predict(self, texts):
        return np.array([0 if "bad" in t else 1 for t in texts])

    def learn(self, texts, y):
        pass


def stream(rng, n, p):
    return ["bad service" if rng.random() < p else "fine thanks" for _ in range(n)]


def test_monitor_alarms_after_shift_only():
    rng = np.random.default_rng(0)
    mon = Monitor(KeywordModel(), arl0=3000, baseline_n=300)
    before = stream(rng, 1500, 0.3)
    after = stream(rng, 800, 0.7)
    for t in before:
        mon.process(t, group="x")
    assert not mon.alerts
    for i, t in enumerate(after):
        if mon.process(t, group="x")["alerts"]:
            break
    assert mon.alerts and i < 150
    a = mon.alerts[0]
    assert a.kind == "negative-share" and a.recent > a.baseline


def test_groups_are_independent():
    rng = np.random.default_rng(1)
    mon = Monitor(KeywordModel(), arl0=3000, baseline_n=200)
    for t in stream(rng, 600, 0.3):
        mon.process(t, group="a")
        mon.process(t, group="b")
    for t in stream(rng, 400, 0.8):
        mon.process(t, group="a")
        mon.process("fine thanks", group="b")
    assert {a.group for a in mon.alerts} == {"a"}


def test_api_roundtrip(tmp_path):
    os.environ["SENTSTREAM_MODELS"] = str(tmp_path / "missing.pkl")  # cold start
    os.environ["SENTSTREAM_BASELINE"] = "20"
    from fastapi.testclient import TestClient

    from app.server import app

    c = TestClient(app)
    c.post("/reset")
    r = c.post("/feedback", json={"text": "@united worst airline ever", "group": "United", "label": 0})
    assert r.status_code == 200 and r.json()["group"] == "United"
    items = [{"text": f"tweet {i}", "group": "Delta"} for i in range(30)]
    assert c.post("/feedback/batch", json=items).json()["processed"] == 30
    s = c.get("/stats").json()
    assert s["processed"] == 31
    assert set(s["groups"]) == {"United", "Delta"}
    assert c.get("/alerts").status_code == 200
