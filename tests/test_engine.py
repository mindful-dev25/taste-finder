import sys; sys.path.insert(0, "backend")
import numpy as np, pytest
from engine import *

@pytest.fixture
def world():
    """300 fake pieces in three visual families."""
    rng = np.random.default_rng(0); c = np.eye(16)[:3]; fam = np.arange(300) % 3
    X = c[fam] + rng.normal(0, .12, (300, 16)); return X / np.linalg.norm(X, axis=1, keepdims=True), fam

def test_no_answers_means_no_opinion(world):
    m = GPTaste(world[0]).fit([]); assert np.allclose(m.mean(), 0) and np.allclose(m.std(), m.amp)

@pytest.mark.parametrize("cls", [GPTaste, Rocchio])
def test_learns_a_simple_taste(world, cls):
    X, fam = world; s = cls(X).fit([(0, None, 1), (3, None, 1), (None, 1, 1), (None, 2, 1)]).mean()
    assert s[fam == 0].mean() > max(s[fam == 1].mean(), s[fam == 2].mean())

def test_holds_two_tastes_at_once(world):
    X, fam = world; s = GPTaste(X).fit([(0, None, 1), (3, None, 1), (1, None, 1), (4, None, 1), (None, 2, 1), (None, 5, 1)]).mean()
    assert s[fam == 0].mean() > .5 and s[fam == 1].mean() > .5 and s[fam == 2].mean() < 0

def test_pair_is_symmetric_and_directional(world):
    m = GPTaste(world[0]).fit([(0, 1, 1), (3, 4, 1)])
    assert m.p_beats(6, 7) > .5 and m.p_beats(6, 7) + m.p_beats(7, 6) == pytest.approx(1)

def test_answers_reduce_uncertainty_nearby_only(world):
    X, fam = world; sd = GPTaste(X).fit([(0, None, 1)]).std(); assert sd[fam == 0].mean() < sd[fam == 1].mean() <= 1.6 + 1e-6

def test_fast_std_matches_full_covariance(world):
    m = GPTaste(world[0]).fit([(0, 1, 1), (None, 2, .25)]); i = np.arange(40); assert np.allclose(m.std(i) ** 2, np.diag(m.cov(i)))

def test_info_gain_prefers_what_we_do_not_know():
    assert info_gain(0., 4.) > info_gain(0., .1) and info_gain(0., 4.) > info_gain(6., 4.) and info_gain(0., 1e-9) == pytest.approx(0, abs=1e-6)

def test_info_gain_matches_simulation():
    rng = np.random.default_rng(0); f = 1. + 2. * rng.standard_normal(400_000)
    exact = entropy(sigmoid(f).mean()) - entropy(sigmoid(f)).mean(); assert info_gain(1., 4.) == pytest.approx(exact, abs=.03)

def test_choosers_return_two_unseen_pieces(world):
    X, fam = world; rng = np.random.default_rng(1); m = GPTaste(X).fit([(0, 1, 1)]); pool = np.arange(50, 300)
    for f in (active_pair, thompson_pair):
        for _ in range(10): a, b = f(m, pool, rng, fam); assert a != b and a >= 50 and b >= 50
    a, b = random_pair(pool, rng, fam); assert a != b and fam[a] == fam[b]

def test_grid_is_varied(world):
    X, fam = world; assert set(fam[spread_grid(X, np.arange(300), 6, np.random.default_rng(0))]) == {0, 1, 2}

def test_recommendations_are_unique_and_varied(world):
    X, _ = world; s = X[:, 0]; pool = np.arange(300); a, b = recommend(X, s, pool, 12, 0), recommend(X, s, pool, 12, .6)
    near = lambda r: (X[r] @ X[r].T).mean(); assert len(set(b)) == 12 and near(b) < near(a)

def test_more_reserves_a_quarter_of_the_page(world):
    X, fam = world; low = np.flatnonzero(fam == 2); got = recommend_with_more(X, X[:, 0], np.arange(300), 24, [low])
    assert len(set(got)) == 24 and sum(fam[got] == 2) >= 6 and fam[got[0]] == 2 and recommend_with_more(X, X[:, 0], np.arange(300), 24, []) == recommend(X, X[:, 0], np.arange(300), 24)

def test_taste_groups_split_families(world):
    X, fam = world; g = taste_groups(X, [0, 3, 6, 1, 4]); assert [set(fam[x]) for x in g] == [{0}, {1}]

def test_evidence_and_profile_edits():
    ix = {"p": 0, "q": 1, "r": 2}; ev = [dict(type="grid", shown=["p", "q"], liked=["p"]), dict(type="pair", a="q", b="r", choice="b"), dict(type="pair", a="p", b="r", choice="neither")]
    assert evidence(ev, ix) == [(0, None, 1), (None, 1, SKIP_WEIGHT), (2, 1, 1), (None, 0, 1), (None, 2, 1)]
    assert (0, None, 1) not in evidence(ev, ix, {"p": 0}) and (2, 1, 2.5) in evidence(ev, ix, {"r": 2.5}) and liked_ids(ev) == ["p", "r"]

def test_taste_groups_match_plain_average_link(world):
    X, _ = world; ids = list(range(12)); got = taste_groups(X, ids, join=2, most=3); plain = [[i] for i in ids]
    while len(plain) > 3:
        s = {(i, j): (X[plain[i]] @ X[plain[j]].T).mean() for i in range(len(plain)) for j in range(i + 1, len(plain))}; i, j = max(s, key=s.get); plain[i] += plain.pop(j)
    assert {frozenset(g) for g in got} == {frozenset(g) for g in plain}
