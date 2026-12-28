"""Tune the GP on designers 50000+. The benchmark reports designers 0+, so tuning can't flatter the result."""
import importlib, itertools, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
b = importlib.import_module("04_benchmark"); E = sys.modules["engine"]

def one(a):
    g, kind, seed = a; which, p1, p2, skip, dims = g
    (b.GPTaste if which == "gp" else b.Rocchio).__init__.__defaults__ = (p1, p2); E.SKIP_WEIGHT = skip
    X = b.X[:, :dims]; b.METHODS["t"] = (b.GPTaste if which == "gp" else b.Rocchio, X / np.linalg.norm(X, axis=1, keepdims=True), "hybrid" if which == "gp" else "greedy")
    o = b.session(("t", kind, seed))[3]; return g, kind, np.mean([r[1] for r in o[2:]]), o[-1][2]

if __name__ == "__main__":
    # gp: kernel length, prior spread. rocchio: weight of likes, weight of dislikes.
    grid = list(itertools.product(["gp"], (.6, 1., 1.6), (.7, 1., 1.6), (.25, .5), (64, 160))) + list(itertools.product(["rocchio"], (1.,), (0., .25, .5, 1.), (.1, .25, .5), (64, 160)))
    jobs = [(g, k, 50000 + s) for g in grid for k in ("look", "words") for s in range(60)]
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(one, jobs, chunksize=8))
    rows = [(np.mean([r[2] for r in R if r[0] == g]), *[np.mean([r[2] for r in R if r[0] == g and r[1] == k]) for k in ("look", "words")], np.mean([r[3] for r in R if r[0] == g]), g) for g in grid]
    print("precision  look  words   AUC   (method, setting 1, setting 2, skip weight, dims)")
    for w in ("gp", "rocchio"):
        for r in sorted((r for r in rows if r[4][0] == w), reverse=True)[:7]: print("%9.3f %5.3f %6.3f %5.3f  %s" % r)
