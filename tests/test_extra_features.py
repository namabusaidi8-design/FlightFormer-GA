import numpy as np

from src.broken_links import broken
from src.extra_features import aircraft, history, load_inputs, norms, predecessors

PLACES = 6


def flights(n=6000, days=75, seed=0):
    """A small made-up airline network on one clock, in the format of extra_features.load()."""
    rng = np.random.default_rng(seed)
    tail = np.sort(rng.integers(0, 40, n))
    dep = np.sort(rng.integers(1440, days * 1440, n)).astype(float)
    dep = dep[np.argsort(rng.permutation(n))]
    order = np.lexsort((dep, tail))
    tail, dep = tail[order], dep[order]
    o, d = np.empty(n, int), np.empty(n, int)
    for i in range(n):
        o[i] = d[i - 1] if i and tail[i] == tail[i - 1] and rng.random() < .95 else rng.integers(PLACES)
        d[i] = (o[i] + rng.integers(1, PLACES)) % PLACES
    span = np.full(n, 90.)
    dd = np.where(rng.random(n) < .3, rng.integers(15, 200, n), rng.integers(-10, 15, n)).astype(float)
    ad = dd + rng.integers(-15, 15, n)
    day = (dep // 1440).astype(int)
    f = dict(OI=o, DI=d, A=tail % 3, TAIL=tail, DOY=day, dep=dep, span=span, arr=dep + span, dd=dd, ad=ad, cut=dep.astype(np.int64) - 120, hour=(dep // 60 % 24).astype(int), used=np.ones(n, bool), period=(day // 30))
    return f


def inputs(f, rows):
    airports = list("ABCDEF")
    norm = norms(f, 2, airports)
    out = aircraft(f, rows, norm, PLACES) | load_inputs(f, rows, norm, PLACES)
    return out


def test_nothing_after_the_cutoff_changes_the_inputs():
    f = flights()
    rows = np.flatnonzero(f["period"] == 2)
    before = inputs(f, rows)
    for query in np.random.default_rng(1).choice(len(rows), 40, replace=False):
        cut, g = f["cut"][rows[query]], {k: v.copy() for k, v in f.items()}
        later_out, later_in = g["dep"] + g["dd"] > cut, g["arr"] + g["ad"] > cut
        g["dd"][later_out] = np.maximum(cut - g["dep"][later_out] + 1, 0) + 333  # still after the cutoff
        g["ad"][later_in] = np.maximum(cut - g["arr"][later_in] + 1, 0) + 444
        after = inputs(g, rows)
        for name in before:
            assert np.isclose(before[name][query], after[name][query], equal_nan=True), name


def test_history_ends_two_days_before():
    f = flights()
    wanted = np.flatnonzero(f["DOY"] == 60)[:20]
    before = dict(history(f, PLACES, wanted))
    g = {k: v.copy() for k, v in f.items()}
    g["dd"][g["DOY"] >= 59] = 500
    after = dict(history(g, PLACES, wanted))
    assert all(np.allclose(before[k], after[k], equal_nan=True) for k in before)
    g["dd"][g["DOY"] == 58] = 500
    assert any(not np.allclose(before[k], v, equal_nan=True) for k, v in history(g, PLACES, wanted))


def test_links_need_the_same_airport_and_no_overlap():
    f = dict(TAIL=np.array([1, 1, 1, 1]), OI=np.array([0, 1, 5, 2]), DI=np.array([1, 2, 3, 0]), dep=np.array([0., 200., 500., 520.]))
    f["arr"] = f["dep"] + 90
    order, ok = predecessors(f, np.arange(4))
    assert list(order) == [0, 1, 2, 3] and list(ok) == [False, True, False, False]


def test_landed_aircraft_is_ready_after_a_normal_turn():
    f = dict(TAIL=np.array([1, 1]), OI=np.array([0, 1]), DI=np.array([1, 2]), A=np.array([0, 0]), dep=np.array([1000., 1200.]), span=np.array([60., 60.]), dd=np.array([0., 0.]), ad=np.array([5., 0.]))
    f["arr"], f["cut"] = f["dep"] + f["span"], f["dep"].astype(np.int64) - 120
    norm = dict(turn=np.full((1, 3), 40.), middle=np.full((1, 3), 50.), support=np.zeros((1, 3)), air=None, waits=None)
    out = aircraft(f, np.arange(2), norm, 3)
    assert out["AIRCRAFT_READY_LATE"][1] == 1065 + 40 - 1200 and np.isnan(out["AIRCRAFT_READY_LATE"][0])


def test_broken_link_is_flagged_only_if_not_yet_visible():
    before, connected = np.zeros((3, 4, 8)), np.zeros((3, 4, 8))
    before[:, :2, 0] = 1
    connected[1:, 0, 0] = 1  # flight 0 breaks at once; 1 and 2 break between the first and second earlier flight
    before[2, 0, 2] = 1  # in flight 2 the newer one had already left by the cutoff
    assert list(broken(before, connected)) == [True, True, False]
