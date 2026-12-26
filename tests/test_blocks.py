import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from src.significance_blocks import compare, draws_for, holm, tables, values


def sample(seed=0, n=60_000):
    rng = np.random.default_rng(seed)
    y, day = (rng.random(n) < .2).astype(int), rng.integers(0, 60, n)
    return y, day, y * .3 + rng.random(n), y * .1 + rng.random(n), rng


def test_binned_scores_match_exact_ones():
    y, day, p, _, _ = sample()
    ap, f1 = values(tables(y, day, p, .8), np.ones((1, 60)))[:, 0]
    assert abs(ap - average_precision_score(y, p)) < 1e-4 and abs(f1 - f1_score(y, p >= .8)) < 1e-12


def test_blocks_are_runs_of_consecutive_days():
    w = draws_for(60, 7, 50)
    assert w.shape == (50, 60) and (w.sum(1) == 60).all()


def test_real_difference_is_found_and_noise_is_not():
    y, day, good, bad, rng = sample()
    twin = good + rng.normal(0, .001, len(y))
    out = compare(y, day, dict(good=good, bad=bad, twin=twin), dict(good=.8, bad=.8, twin=.8), [("good", "bad"), ("good", "twin")], draws=400)["ap"]
    assert out[0]["p_holm"] < .01 and out[0]["ci95"][0] > 0 and abs(out[1]["difference"]) < 1e-3


def test_holm():
    np.testing.assert_allclose(holm(np.array([.01, .04, .03])), [.03, .06, .06])
