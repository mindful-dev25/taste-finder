import time, pytest
from fastapi.testclient import TestClient
from backend.main import app, INDEX, ITEMS
c = TestClient(app)

def play(pairs=8, prefer=None, seed=5):
    ev = []
    for _ in range(2 + pairs):
        s = c.post("/api/next", json=dict(seed=seed, events=ev)).json(); ids = [i["id"] for i in s["items"]]
        if s["type"] == "grid": ev.append(dict(type="grid", shown=ids, liked=ids[:3]))
        else: ev.append(dict(type="pair", a=ids[0], b=ids[1], choice="a"))
    return ev

def test_flow_never_repeats_a_piece():
    ev = play(); seen = [i for e in ev for i in (e["shown"] if e["type"] == "grid" else (e["a"], e["b"]))]
    assert [e["type"] for e in ev] == ["grid"] * 2 + ["pair"] * 8 and len(seen) == len(set(seen))

def test_same_answers_give_the_same_screen():
    b = dict(seed=5, events=play(3)); x, y = (c.post("/api/next", json=b).json()["items"] for _ in "ab"); assert x == y

def test_every_fourth_pair_is_a_random_check():
    ev = play(8); got = [c.post("/api/next", json=dict(seed=5, events=ev[:2 + n])).json()["check"] for n in range(8)]
    assert got == [False, False, False, True] * 2

def test_profile_and_edits():
    ev = play(); p = c.post("/api/profile", json=dict(events=ev)).json(); seen = {i for e in ev for i in (e["shown"] if e["type"] == "grid" else (e["a"], e["b"]))}
    assert len(p["recommendations"]) == 24 and not seen & {r["id"] for r in p["recommendations"]} and len(p["map"]) == len(ITEMS)
    mine = lambda r: {i["id"] for g in r["sides"] + [r["loose"]] for i in g}; gone = sorted(mine(p))[0]; q = c.post("/api/profile", json=dict(events=ev, weights={gone: 0})).json()
    assert mine(q) == mine(p) - {gone} and all(len(g) > 1 for g in p["sides"]) and all(r["because"]["id"] != gone for r in q["recommendations"])

def test_less_and_more_move_the_matches():
    ev = play(16); p = c.post("/api/profile", json=dict(events=ev)).json(); assert p["sides"]
    for side in p["sides"]:
        ids = {i["id"] for i in side}
        def share(w): return sum(r["because"]["id"] in ids for r in c.post("/api/profile", json=dict(events=ev, weights={i: w for i in ids})).json()["recommendations"])
        less, normal, more = share(.4), share(1), share(2.5); assert less <= normal <= more and more >= 6 and more > less

def test_more_works_with_every_filter():
    ev = play(16); ids = [i["id"] for i in c.post("/api/profile", json=dict(events=ev)).json()["sides"][-1]]
    for k in {i["kind"] for i in ITEMS}:
        r = c.post("/api/profile", json=dict(events=ev, kind=k, weights={i: 2.5 for i in ids})); assert r.status_code == 200 and {x["kind"] for x in r.json()["recommendations"]} == {k}

def test_page_is_never_cached():
    r = c.get("/"); assert r.status_code == 404 or r.headers["cache-control"] == "no-cache"          # 404 when the web app isn't built

def test_kind_filter(): assert {r["kind"] for r in c.post("/api/profile", json=dict(events=play(2), kind="rug")).json()["recommendations"]} == {"rug"}

def test_nothing_liked_is_handled():
    s = c.post("/api/next", json=dict(events=[])).json(); ev = [dict(type="grid", shown=[i["id"] for i in s["items"]], liked=[])]
    assert c.post("/api/next", json=dict(events=ev)).status_code == 200 and c.post("/api/profile", json=dict(events=ev)).json()["recommendations"] == []

def test_bad_input_is_rejected_and_unknown_ids_ignored():
    assert c.post("/api/next", json=dict(events=[dict(type="pair", a="x", b="y", choice="maybe")])).status_code == 422
    assert c.post("/api/next", json=dict(events=[dict(type="pair", a="nope", b="nada", choice="a")])).status_code == 200

def test_long_session_stays_fast():
    ev = play(40); t = time.perf_counter(); c.post("/api/next", json=dict(events=ev)); assert time.perf_counter() - t < .5

def test_every_photo_exists():
    from pathlib import Path; assert all((Path("data/images") / f"{i}.webp").exists() for i in INDEX)
