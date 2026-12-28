"""Taste engine: learns a designer's preferences from clicks on images.

Two learners share one interface, so they can be compared fairly:

* Rocchio  - the simple baseline. One taste vector = liked average minus disliked average.
* GPTaste  - Gaussian Process preference learning. Every click is evidence about a hidden
             "how much do they like it" function over the whole catalogue. It gives a score
             AND an uncertainty, and it can hold several separate tastes at once.

Evidence is a list of (plus, minus, weight) triples of catalogue indices:
    like     (i, None, 1)      dislike  (None, i, 1)      a beat b  (a, b, 1)
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

SKIP_WEIGHT = 0.25   # not picking a photo in a grid is only a faint "no"

def evidence(events, index, weights=None):
    """Turn raw interaction events from the browser into (plus, minus, weight) triples.

    `weights` holds the user's own edits to their profile, per liked piece:
    0 = forget it, 0.4 = less of this, 2.5 = more of this.
    """
    weights = weights or {}; out = []
    def like(i, over=None):
        w = float(weights.get(i, 1.0))
        if w > 0: out.append((index[i], None if over is None else index[over], w))
    for e in events:
        if e["type"] == "grid":
            shown = [i for i in e["shown"] if i in index]; liked = {i for i in e["liked"] if i in shown}
            for i in shown:
                if i in liked: like(i)
                else: out.append((None, index[i], SKIP_WEIGHT))
        elif e["type"] == "pair" and e["a"] in index and e["b"] in index:
            a, b, c = e["a"], e["b"], e["choice"]
            if c == "a": like(a, over=b)
            elif c == "b": like(b, over=a)
            elif c == "both": like(a); like(b)
            elif c == "neither": out += [(None, index[a], 1.0), (None, index[b], 1.0)]
    return out

def liked_ids(events):
    """Every piece they chose, newest last, without repeats."""
    out = []
    for e in events:
        if e["type"] == "grid": out += e["liked"]
        else: out += {"a": [e["a"]], "b": [e["b"]], "both": [e["a"], e["b"]]}.get(e["choice"], [])
    return list(dict.fromkeys(out))

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Rocchio:
    name = "rocchio"
    def __init__(self, X, beta=1.0, gamma=1.0): self.X, self.beta, self.gamma, self.q = X, beta, gamma, np.zeros(X.shape[1])

    def fit(self, ev):
        pos, neg = [(p, w) for p, _, w in ev if p is not None], [(m, w) for _, m, w in ev if m is not None]
        avg = lambda r: sum(self.X[i] * w for i, w in r) / sum(w for _, w in r) if r else 0
        self.q = self.beta * avg(pos) - self.gamma * avg(neg) + np.zeros(self.X.shape[1])
        return self

    def mean(self, idx=None): return (self.X if idx is None else self.X[idx]) @ self.q


class GPTaste:
    name = "gp"
    def __init__(self, X, length=1.0, amp=1.6): self.X, self.length, self.amp, self.m = X, length, amp, 0

    def k(self, A, B): return self.amp ** 2 * np.exp((A @ B.T - 1) / self.length)      # rows are unit vectors

    def _cross(self, idx):
        """Covariance between f(items) and each piece of evidence."""
        K = self.k(self.X[idx], self.X[self.items])
        return K[:, self.p] * self.has_p - K[:, self.n] * self.has_n

    def fit(self, ev):
        self.m = len(ev)
        if not ev: return self
        self.items, inv = np.unique([i for p, m, _ in ev for i in (p, m) if i is not None], return_inverse=True)
        pos = {int(i): r for r, i in enumerate(self.items)}
        self.p = np.array([pos[p] if p is not None else 0 for p, _, _ in ev]); self.has_p = np.array([p is not None for p, _, _ in ev], float)
        self.n = np.array([pos[m] if m is not None else 0 for _, m, _ in ev]); self.has_n = np.array([m is not None for _, m, _ in ev], float)
        w = np.array([w for *_, w in ev])
        C = self._cross(self.items)
        K = (C[self.p].T * self.has_p - C[self.n].T * self.has_n).T
        K = (K + K.T) / 2 + 1e-6 * np.eye(self.m)
        g = np.zeros(self.m)                                   # Laplace approximation, Newton steps
        for _ in range(30):
            s = sigmoid(g); W = np.maximum(w * s * (1 - s), 1e-9); r = np.sqrt(W)
            L = np.linalg.cholesky(np.eye(self.m) + r[:, None] * K * r)
            b = W * g + w * (1 - s)
            a = b - r * np.linalg.solve(L.T, np.linalg.solve(L, r * (K @ b)))
            new = K @ a; done = np.abs(new - g).max() < 1e-5; g = new
            if done: break
        self.a, self.r, self.L = a, r, L
        return self

    def mean(self, idx=None):
        idx = np.arange(len(self.X)) if idx is None else np.asarray(idx)
        return self._cross(idx) @ self.a if self.m else np.zeros(len(idx))

    def cov(self, idx):
        idx = np.asarray(idx); K = self.k(self.X[idx], self.X[idx])
        if self.m:
            V = np.linalg.solve(self.L, self.r[:, None] * self._cross(idx).T); K = K - V.T @ V
        return K

    def std(self, idx=None):
        idx = np.arange(len(self.X)) if idx is None else np.asarray(idx); v = np.full(len(idx), self.amp ** 2)
        if self.m:
            V = np.linalg.solve(self.L, self.r[:, None] * self._cross(idx).T); v = v - (V ** 2).sum(0)
        return np.sqrt(np.maximum(v, 1e-9))

    def p_beats(self, a, b):
        """Chance that a is preferred to b, allowing for how unsure we still are."""
        mu = self.mean([a, b]); C = self.cov([a, b]); var = C[0, 0] + C[1, 1] - 2 * C[0, 1]
        return float(sigmoid((mu[0] - mu[1]) / np.sqrt(1 + np.pi * max(var, 0) / 8)))


# ---------- choosing what to show ----------

def spread_grid(X, pool, n, rng, avoid=None):
    """Broad, varied photos: farthest-point selection from a random subset of the pool."""
    pool = rng.choice(pool, min(len(pool), 400), replace=False)
    chosen = [int(pool[0])]; near = X[pool] @ X[chosen[0]]
    if avoid is not None and len(avoid): near = np.maximum(near, (X[pool] @ X[avoid].T).max(1))
    while len(chosen) < min(n, len(pool)):
        j = int(np.argmin(near + 0.15 * rng.random(len(pool)))); chosen.append(int(pool[j])); near = np.maximum(near, X[pool] @ X[pool[j]]); near[j] = 9
    return chosen

def entropy(p): p = np.clip(p, 1e-9, 1 - 1e-9); return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

def info_gain(mu, var):
    """BALD (Houlsby et al. 2011): bits we expect one answer to teach us about their taste.
    High when WE are unsure, not merely when the two pieces are equally nice."""
    mu, var, c = mu * np.sqrt(np.pi / 8), var * np.pi / 8, np.pi * np.log(2) / 2      # logistic -> probit scale
    p = sigmoid(mu / np.sqrt(1 + var) * np.sqrt(8 / np.pi))
    return entropy(p) - np.sqrt(c / (var + c)) * np.exp(-mu ** 2 / (2 * (var + c)))

def active_pair(model, pool, rng, kinds=None, taste=0.5, n=160):
    """Two pieces whose comparison teaches the most, leaning towards ones they may like."""
    pool = rng.choice(pool, min(len(pool), 1200), replace=False)
    mu, sd = model.mean(pool), model.std(pool)
    top = pool[np.argsort(-(taste * mu + (1 - taste) * sd + 0.05 * rng.random(len(pool))))[:n]]
    mu, C = model.mean(top), model.cov(top); d = np.diag(C)
    gain = info_gain(mu[:, None] - mu, np.maximum(d[:, None] + d - 2 * C, 1e-9))
    np.fill_diagonal(gain, -9)
    if kinds is not None: gain = np.where(kinds[top][:, None] == kinds[top], gain, gain - 0.5)   # chair v chair is a fairer question
    i, j = np.unravel_index(np.argmax(gain), gain.shape)
    return int(top[i]), int(top[j])

def thompson_pair(model, pool, rng, kinds=None, n=300):
    """Dueling Thompson sampling: the favourites from two random draws of what their taste could be."""
    pool = rng.choice(pool, min(len(pool), 1200), replace=False)
    top = pool[np.argsort(-(model.mean(pool) + model.std(pool) * rng.standard_normal(len(pool))))[:n]]
    C = model.cov(top); draws = rng.multivariate_normal(model.mean(top), C + 1e-6 * np.eye(len(top)), size=2, method="cholesky")
    i = int(np.argmax(draws[0])); second = draws[1].copy(); second[i] = -np.inf
    if kinds is not None: second = np.where(kinds[top] == kinds[top[i]], second, second - 9)
    return int(top[i]), int(top[int(np.argmax(second))])

def random_pair(pool, rng, kinds):
    a = int(rng.choice(pool)); same = pool[(kinds[pool] == kinds[a]) & (pool != a)]
    return a, int(rng.choice(same if len(same) else pool[pool != a]))

def lean(X, score, kept, weights, pull=0.6):
    """Less / More must be easy to see. A piece rises or falls with the weight of the pick it is closest to.
    The refit alone hardly moved sides with only a few picks."""
    near = (X @ X[kept].T).argmax(1)
    return score + pull * score.std() * np.log(np.asarray(weights, float))[near]

def recommend(X, score, pool, n, variety=0.35, short=200):
    """Greedy best-but-different (MMR), so the page isn't twelve copies of one chair."""
    pool = np.asarray(pool)
    if not len(pool): return []
    top = pool[np.argsort(-score[pool])[:short]]; s = score[top]
    s = (s - s.min()) / (np.ptp(s) + 1e-9); near = np.zeros(len(top)); left = np.ones(len(top), bool); out = []
    for _ in range(min(n, len(top))):
        v = np.where(left, (1 - variety) * s - variety * near, -np.inf); j = int(np.argmax(v))
        out.append(int(top[j])); left[j] = False; near = np.maximum(near, X[top] @ X[top[j]])
    return out

def recommend_with_more(X, score, pool, n, more):
    """`more` = one list of pieces per side they asked for more of. Each gets at least a quarter of the page,
    spread from the top row down, however few picks it was learned from."""
    kept = []
    for own in more: kept += recommend(X, score, np.setdiff1d(np.intersect1d(pool, own), kept), n // 4)
    rest = recommend(X, score, np.setdiff1d(pool, kept), n - len(kept)); out = []
    while kept or rest: out += kept[:1] + rest[:1]; kept, rest = kept[1:], rest[1:]
    return out

def taste_groups(X, liked, join=0.25, most=4):
    """Group what they liked into separate tastes (average-link clustering), biggest first."""
    groups = [[i] for i in dict.fromkeys(liked)]; ids = [g[0] for g in groups]
    S = X[ids] @ X[ids].T; np.fill_diagonal(S, -9)
    while len(groups) > 1:
        i, j = sorted(np.unravel_index(np.argmax(S), S.shape))
        if S[i, j] < join and len(groups) <= most: break
        a, b = len(groups[i]), len(groups[j]); row = (a * S[i] + b * S[j]) / (a + b)      # average-link update
        S[i], S[:, i], S[i, i] = row, row, -9; S = np.delete(np.delete(S, j, 0), j, 1); groups[i] += groups.pop(j)
    return sorted(groups, key=len, reverse=True)
