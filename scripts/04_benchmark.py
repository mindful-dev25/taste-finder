"""Which method learns taste fastest? Simulated designers, whose taste the engine never sees.

Designer A ("look")   likes 1-3 visual neighbourhoods in DINOv2 space. The engine only has SigLIP 2.
Designer B ("words")  likes pieces whose shop listing mentions 1-2 words (velvet, rustic, brass...). No vision model involved.
Both answer with noise. "sides" = for people with 2+ tastes, the share of those tastes found in the 12 picks. Scores use only pieces the designer has NOT been shown.
"""
import argparse, json, os, re, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"   # one thread each, 12 workers
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, "backend")
from engine import *

items = json.loads(Path("data/catalog.json").read_text(encoding="utf8")); KINDS = np.array([i["kind"] for i in items]); N = len(items); ALL = np.arange(N)
HALF = np.load("data/style.npz")["X"]; B = np.load("data/bench.npz"); X = B["centred"]; RAWX, DINO = B["raw"], B["dino"][:, :64]
DINO = DINO / np.linalg.norm(DINO, axis=1, keepdims=True); X64 = X[:, :64] / np.linalg.norm(X[:, :64], axis=1, keepdims=True)   # best size for Rocchio in tuning
TEXT = [" ".join(i[f] for f in ("title", "color", "material", "style")).lower() for i in items]
WORDS = {"mid-century": r"mid.?century", "rustic": r"rustic|farmhouse|reclaimed|distressed", "velvet": r"velvet", "leather": r"leather", "industrial": r"industrial|iron|pipe",
         "gold": r"gold|brass|gilt|gilded", "marble": r"marble", "glass": r"glass", "tufted": r"tuft", "boho": r"boho|rattan|wicker|jute|woven|bamboo", "blue": r"blue|navy|teal|indigo",
         "carved antique": r"mahogany|walnut.*inlay|carved|ormolu|marquetry", "black": r"black|ebon", "geometric": r"geometric|moroccan|trellis"}
TAGS = {w: np.array([bool(re.search(rx, t)) for t in TEXT]) for w, rx in WORDS.items()}
GRIDS, PAIRS, MARKS = 2, 20, (2, 5, 8, 12, 16, 22)

def designer(kind, rng):
    if kind == "look":
        c = rng.choice(N, rng.integers(1, 4), replace=False); S = DINO @ DINO[c].T; sim = S.max(1); u = (sim - sim.mean()) / sim.std(); like = u >= np.quantile(u, .95)
        return u * 1.6, like, [like & (S.argmax(1) == j) for j in range(len(c))]
    ws = [w for w in WORDS if TAGS[w].sum() >= 25]; pick = rng.choice(ws, rng.integers(1, 3), replace=False); like = np.any([TAGS[w] for w in pick], 0)
    return np.where(like, 2.2, -1.2) + rng.normal(0, .4, N), like, [TAGS[w] for w in pick]

METHODS = {  # learner, space, how the next pair is chosen
    "Rocchio + random":        (Rocchio, X64, "random"),
    "Rocchio + more-like-this": (Rocchio, X64, "greedy"),
    "Rocchio + like-this, half": (Rocchio, HALF, "greedy"),
    "GP + random":             (GPTaste, X, "random"),
    "GP + active (BALD)":      (GPTaste, X, "active"),
    "GP + Thompson":           (GPTaste, X, "thompson"),
    "GP + hybrid":             (GPTaste, X, "hybrid"),
    "GP + active, keep type":  (GPTaste, RAWX, "active"),
    "GP + active, half (ships)":  (GPTaste, HALF, "active"),
}

def auc(s, y):
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(len(s)); p = y.sum(); return (r[y].sum() - p * (p - 1) / 2) / (p * (len(y) - p))

def session(args):
    name, kind, seed = args; cls, S, how = METHODS[name]; rng = np.random.default_rng(seed); u, like, tastes = designer(kind, rng)
    ids = {i: i for i in range(N)}; ev, seen, out, lat = [], [], [], []
    def yes(i): return rng.random() < sigmoid(u[i] * 1.5 - 1.5)
    for step in range(1, GRIDS + PAIRS + 1):
        t = time.perf_counter(); model = cls(S).fit(evidence(ev, ids)); pool = np.setdiff1d(ALL, seen)
        if step <= GRIDS: shown = spread_grid(S, pool, 12, rng, np.array(seen, int))
        elif how == "random": shown = random_pair(pool, rng, KINDS)
        elif how == "greedy":
            a, b = recommend(S, model.mean(), pool, 2); shown = (a, b)
        else:
            use = how if how != "hybrid" else ("active" if step % 2 else "thompson")
            shown = (active_pair if use == "active" else thompson_pair)(model, pool, rng, KINDS)
        lat.append(time.perf_counter() - t); shown = [int(i) for i in shown]; seen += shown
        if step <= GRIDS: ev.append(dict(type="grid", shown=shown, liked=[i for i in shown if yes(i)]))
        else:
            a, b = shown; ya, yb = yes(a), yes(b)
            c = "neither" if not ya and not yb else "both" if ya and yb and abs(u[a] - u[b]) < .5 else "a" if u[a] + rng.gumbel() * .5 > u[b] + rng.gumbel() * .5 else "b"
            ev.append(dict(type="pair", a=a, b=b, choice=c))
        if step in MARKS:
            m = cls(S).fit(evidence(ev, ids)); s = m.mean(); rest = np.setdiff1d(ALL, seen); rec = recommend(S, s, rest, 12)
            q = rng.choice(rest, (400, 2)); d = np.abs(u[q[:, 0]] - u[q[:, 1]]) > 1; q = q[d]
            G = DINO[rec] @ DINO[rec].T; out.append((step, like[rec].mean(), auc(s[rest], like[rest]), np.mean((s[q[:, 0]] > s[q[:, 1]]) == (u[q[:, 0]] > u[q[:, 1]])), 1 - (G.sum() - 12) / 132, like[rest].mean(), np.mean([t[rec].any() for t in tastes]), len(set(KINDS[rec]))))
    return name, kind, len(tastes), out, float(np.median(lat[GRIDS:]) * 1000)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--designers", type=int, default=60); ap.add_argument("--only", default=""); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    names = [n for n in METHODS if a.only in n]; jobs = [(n, k, a.seed + s) for n in names for k in ("look", "words") for s in range(a.designers)]
    t = time.time()
    with ProcessPoolExecutor(12) as ex: rows = list(ex.map(session, jobs, chunksize=4))
    res = {}
    for k in ("look", "words"):
        print(f"\n== designer '{k}' - precision@12 of recommendations after N screens (chance {np.mean([o[5] for r in rows if r[1] == k for o in r[3]]):.2f})")
        print(f"{'method':28}" + "".join(f"{m:>7}" for m in MARKS) + "   +-se  sides    AUC  pairAcc  variety  types  ms/step")
        for n in names:
            mine = [r for r in rows if r[0] == n and r[1] == k]; R = np.array([r[3] for r in mine]); sides = np.array([r[3] for r in mine if r[2] > 1])[:, :, 6].mean(0); M = R.mean(0); se = R[:, -1, 1].std() / len(R) ** .5; ms = np.median([r[4] for r in rows if r[0] == n and r[1] == k])
            print(f"{n:28}" + "".join(f"{v:7.2f}" for v in M[:, 1]) + f"  {se:5.3f}  {sides[-1]:5.2f}  {M[-1, 2]:5.2f}  {M[-1, 3]:7.2f}  {M[-1, 4]:7.2f}  {M[-1, 7]:5.1f}  {ms:7.1f}")
            res[f"{n}|{k}"] = dict(steps=list(MARKS), precision=M[:, 1].round(4).tolist(), se=round(float(se), 4), sides_covered=sides.round(4).tolist(), auc=M[:, 2].round(4).tolist(), pair_acc=M[:, 3].round(4).tolist(), variety=M[:, 4].round(4).tolist(), types=M[:, 7].round(2).tolist(), ms=round(float(ms), 1))
    if not a.only: Path("data/benchmark.json").write_text(json.dumps(dict(designers=a.designers, seed=a.seed, pieces=N, results=res), indent=1))
    print("took", round(time.time() - t), "s")
