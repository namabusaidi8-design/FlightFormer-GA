import numpy as np
import pytest

from src.richer_policy import Router, ece, strict


def flights(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(-1.5, 1.2, n)
    return x, x + rng.normal(0, .5, n), (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int), rng.normal(size=(n, 3)), rng.integers(0, 60, n)


def test_budget_is_never_exceeded():
    x, _, _, _, batch = flights()
    assert not strict(x, batch, 0).any() and strict(x, batch, 100).all()
    for budget in (10, 33.3, 50):
        used = strict(x, batch, budget).sum()
        assert used == int(np.floor(len(x) * budget / 100 + 1e-9))


def test_ties_are_stable_and_later_batches_do_not_matter():
    _, _, _, _, batch = flights()
    same = np.zeros(len(batch))
    assert np.array_equal(strict(same, batch, 20), strict(same, batch, 20))
    assert strict(same[:10], np.zeros(10, dtype=int), 30).tolist() == [True] * 3 + [False] * 7
    x = flights()[0]
    changed = np.where(batch > 30, 99., x)
    assert np.array_equal(strict(x, batch, 20)[batch <= 30], strict(changed, batch, 20)[batch <= 30])


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        strict(np.array([1., np.nan]), np.zeros(2, dtype=int), 50)
    with pytest.raises(ValueError):
        strict(np.ones(2), np.zeros(2, dtype=int), 101)


def test_router_uses_only_cheap_inputs_and_is_repeatable():
    x, t, y, context, _ = flights(20000)
    a, b = Router(x, t, y, context, 0.), Router(x, t, y, context, 0.)
    assert np.array_equal(a.rank(x, context), b.rank(x, context)) and np.isfinite(a.rank(x, context)).all()
    assert a.inputs(x, context).shape[1] == 5  # score, distance to the threshold, three context columns; no Transformer score, no outcome


def test_calibration_error():
    p = np.full(1000, .3)
    assert ece((np.arange(1000) < 300).astype(int), p) < 1e-9 < .19 < ece((np.arange(1000) < 100).astype(int), p)
