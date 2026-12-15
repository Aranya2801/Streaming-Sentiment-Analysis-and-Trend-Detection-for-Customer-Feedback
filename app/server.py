"""Small HTTP service around sentstream.Monitor.

    uvicorn app.server:app --port 8000

POST /feedback          one item: {"text": ..., "group": "United", "label": 0}
POST /feedback/batch    list of items
GET  /stats             per-group negative share, baseline, CUSUM vs threshold
GET  /alerts            most recent alerts
GET  /events            server-sent events, one per processed item
GET  /                  a bare-bones live page

Everything is in memory and single-process on purpose. The point is to show the
monitor working on a live feed, not to be a product.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from sentstream import models
from sentstream.data import REASONS
from sentstream.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = Path(os.environ.get("SENTSTREAM_MODELS", ROOT / "models" / "models.pkl"))


def make_monitor() -> Monitor:
    arl0 = int(os.environ.get("SENTSTREAM_ARL0", 2000))
    baseline = int(os.environ.get("SENTSTREAM_BASELINE", 300))
    if MODEL_FILE.exists():
        with open(MODEL_FILE, "rb") as f:
            m = pickle.load(f)
        return Monitor(m["sentiment"], issues=m["issues"], issue_names=m["issue_names"],
                       arl0=arl0, baseline_n=baseline)
    # No trained models: start cold and learn from whatever labels get posted.
    return Monitor(models.OnlineSGD(), arl0=arl0, baseline_n=baseline)


class Item(BaseModel):
    text: str
    group: str = "all"
    label: int | None = None  # 0 negative, 1 neutral, 2 positive
    time: str | None = None


app = FastAPI(title="sentstream", version="0.3.0")
app.state.monitor = make_monitor()
app.state.listeners: set[asyncio.Queue] = set()


def _publish(event: dict):
    for q in list(app.state.listeners):
        if q.qsize() < 1000:  # drop events for a client that isn't reading
            q.put_nowait(event)


@app.post("/feedback")
async def feedback(item: Item):
    out = app.state.monitor.process(item.text, time=item.time, group=item.group,
                                    label=item.label)
    _publish(out)
    return out


@app.post("/feedback/batch")
async def feedback_batch(items: list[Item]):
    outs = [app.state.monitor.process(i.text, time=i.time, group=i.group, label=i.label)
            for i in items]
    for o in outs:
        _publish(o)
    return {"processed": len(outs), "alerts": [a for o in outs for a in o["alerts"]]}


@app.get("/stats")
def stats():
    return app.state.monitor.snapshot()


@app.get("/alerts")
def alerts(limit: int = 50):
    return [a.as_dict() for a in app.state.monitor.alerts[-limit:]][::-1]


@app.get("/issues")
def issue_names():
    return REASONS


@app.post("/reset")
def reset():
    app.state.monitor = make_monitor()
    return {"ok": True}


@app.get("/events")
async def events():
    q: asyncio.Queue = asyncio.Queue()
    app.state.listeners.add(q)

    async def gen():
        try:
            while True:
                ev = await q.get()
                yield f"data: {json.dumps(ev)}\n\n"
        finally:
            app.state.listeners.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
