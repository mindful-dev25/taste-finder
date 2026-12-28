"""HTTP API. Stateless: the browser keeps the answers and sends them each time, and refitting
the taste model from scratch takes milliseconds. Any copy of the server can answer any request."""
import hashlib, json, time
from pathlib import Path
from typing import Literal, Union
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import engine as E

ROOT = Path(__file__).resolve().parent.parent
ITEMS = json.loads((ROOT / "data/catalog.json").read_text(encoding="utf8"))
Z = np.load(ROOT / "data/style.npz"); X, XY = Z["X"], Z["xy"]
INDEX = {it["id"]: n for n, it in enumerate(ITEMS)}; KINDS = np.array([i["kind"] for i in ITEMS]); ALL = np.arange(len(ITEMS))
GRIDS, CHECK_EVERY = 2, 4
Id = Field(max_length=40)

class Grid(BaseModel):
    type: Literal["grid"]; shown: list[str] = Field(max_length=24); liked: list[str] = Field(max_length=24)
class Pair(BaseModel):
    type: Literal["pair"]; a: str = Id; b: str = Id; choice: Literal["a", "b", "both", "neither"]
class Session(BaseModel):
    seed: int = 0
    events: list[Union[Grid, Pair]] = Field(default=[], max_length=200)
    weights: dict[str, float] = Field(default={}, max_length=400)
class ProfileRequest(Session):
    kind: str | None = Field(default=None, max_length=20); count: int = Field(default=24, ge=1, le=60)

app = FastAPI(title="Taste finder"); app.add_middleware(GZipMiddleware, minimum_size=1000)

def card(n):
    it = ITEMS[n]; return {k: it[k] for k in ("id", "kind", "title", "maker", "date", "source", "w", "h")} | {"image": f"/images/{it['id']}.webp"}

def load(s: Session):
    events = [e.model_dump() for e in s.events]
    rng = np.random.default_rng(int(hashlib.sha256(json.dumps([s.seed, events]).encode()).hexdigest()[:12], 16))   # same answers, same next screen
    seen = {i for e in events for i in (e["shown"] if e["type"] == "grid" else (e["a"], e["b"])) if i in INDEX}
    model = E.GPTaste(X).fit(E.evidence(events, INDEX, s.weights))
    return events, model, np.array(sorted(INDEX[i] for i in seen), int), rng

@app.get("/api/health")
def health(): return {"ok": True, "pieces": len(ITEMS)}

@app.post("/api/next")
def next_screen(s: Session):
    t = time.perf_counter(); events, model, seen, rng = load(s); pool = np.setdiff1d(ALL, seen); pairs = sum(e["type"] == "pair" for e in events)
    if len(events) < GRIDS:
        out = {"type": "grid", "items": [card(i) for i in E.spread_grid(X, pool, 12, rng, seen)]}
    else:
        check = pairs % CHECK_EVERY == CHECK_EVERY - 1          # a random pair: the only fair test of our guesses
        a, b = E.random_pair(pool, rng, KINDS) if check else E.active_pair(model, pool, rng, KINDS)
        if rng.random() < .5: a, b = b, a
        out = {"type": "pair", "items": [card(a), card(b)], "check": check, "guess": round(model.p_beats(a, b), 3)}
    return out | {"ms": round((time.perf_counter() - t) * 1000, 1)}

@app.post("/api/profile")
def profile(s: ProfileRequest):
    t = time.perf_counter(); events, model, seen, _ = load(s); mu, sd = model.mean(), model.std()
    pool = np.setdiff1d(ALL, seen)
    if s.kind: pool = pool[KINDS[pool] == s.kind]
    picks = [i for i in E.liked_ids(events) if i in INDEX and s.weights.get(i, 1) > 0]; kept = [INDEX[i] for i in picks]
    groups = E.taste_groups(X, kept) if kept else []
    sides = [g for g in groups if len(g) > 1]; loose = [i for g in groups if len(g) == 1 for i in g]   # one pick isn't a taste yet
    recs = []
    if kept:
        near = np.array(kept)[(X @ X[kept].T).argmax(1)]; more = [np.flatnonzero(np.isin(near, g)) for g in sides if s.weights.get(ITEMS[g[0]]["id"], 1) > 1]
        recs = E.recommend_with_more(X, E.lean(X, mu - .3 * sd, kept, [s.weights.get(i, 1) for i in picks]), pool, s.count, more)
    out = []
    for i in recs:
        why = max(kept, key=lambda j: X[i] @ X[j]); out.append(card(i) | {"because": card(why)})
    return {"sides": [[card(i) for i in g] for g in sides], "loose": [card(i) for i in loose], "recommendations": out,
            "map": E.sigmoid(mu).round(2).tolist(), "sure": round(float(1 - sd.mean() / model.amp), 3), "ms": round((time.perf_counter() - t) * 1000, 1)}

@app.get("/api/map")
def taste_map(): return {"points": [[round(float(x), 3), round(float(y), 3)] for x, y in XY], "ids": [i["id"] for i in ITEMS]}

class Pages(StaticFiles):
    """Browsers must ask for the page again each time, or they keep an old version after an update."""
    def file_response(self, full_path, *a, **k):
        r = super().file_response(full_path, *a, **k)
        if str(full_path).endswith(".html"): r.headers["Cache-Control"] = "no-cache"
        return r

app.mount("/images", StaticFiles(directory=ROOT / "data/images"), name="images")
if (ROOT / "frontend/dist").exists(): app.mount("/", Pages(directory=ROOT / "frontend/dist", html=True), name="app")
