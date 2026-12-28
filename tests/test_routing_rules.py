import numpy as np
import pytest

from src.evidence import Rule, clock_hour, found_in_top, four_groups


def sample(n=20_000):
    rng = np.random.default_rng(0)
    truth = rng.normal(-1.5, 1.5, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-truth))).astype(int)
    return truth + rng.normal(0, .5, n), truth + rng.normal(0, .5, n), y


def test_budgets_are_nested_and_hit_their_share():
    x, t, y = sample()
    for kind in ("distance", "bands"):
        rule, before = Rule(x, t, y, kind), np.zeros(len(x), dtype=bool)
        for budget in (0, 10, 20, 30, 50, 100):
            now = rule.pick(x, budget)
            assert abs(now.mean() - budget / 100) < .001 and not np.any(before & ~now)
            before = now


def test_routing_depends_on_the_xgboost_score_only():
    x, t, y = sample()
    rule = Rule(x, t, y, "bands")
    assert np.array_equal(rule.pick(x, 30)[:100], rule.pick(x[:100], 30))  # one flight's choice does not depend on the others


def test_four_groups_add_up():
    x, t, y = sample()
    f = (x + t) / 2
    r = four_groups(y, x, t, f, dict(xgboost=0., transformer=0., fusion=0.))
    wrong = lambda s: int(((s >= 0) != (y == 1)).sum())
    assert r["fusion_vs_xgboost"]["net_fewer_errors"] == wrong(x) - wrong(f)


def test_alert_budget_counts():
    y, day = np.array([1, 0, 0, 1]), np.array([1, 1, 2, 2])
    assert found_in_top(y, day, np.array([2., 1., 2., 1.]), .5)["delays_found"] == 1


def test_rules_survive_repeated_scores_and_small_samples():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < .2).astype(int)
    few = rng.choice([-2., -1., 1.], 5000)
    cases = [(np.zeros(5000), rng.normal(size=5000), y), (few, few + .1, y), (np.array([0., 1.]), np.array([.5, .5]), np.array([0, 1])), (few, few, np.zeros(5000, int))]
    for x, t, label in cases:
        for kind in ("distance", "bands"):
            rule = Rule(x, t, label, kind)
            assert np.isfinite(rule.rank(x)).all()
            assert not rule.pick(x, 0).any() and rule.pick(x, 100).all()
            assert np.array_equal(rule.pick(x, 30), Rule(x, t, label, kind).pick(x, 30))
    assert not Rule(np.arange(3.), np.arange(3.), np.array([0, 0, 1]), "distance").pick(np.arange(3.), 10).any()  # 10% of three flights is none


def test_rules_refuse_bad_input():
    x, t, y = sample(100)
    rule = Rule(x, t, y, "distance")
    for bad in (-1, 101):
        with pytest.raises(ValueError):
            rule.limit(bad)
    with pytest.raises(ValueError):
        rule.pick(np.array([np.nan]), 10)
    with pytest.raises(ValueError):
        Rule(np.append(x, np.inf), np.append(t, 0), np.append(y, 0), "bands")


def test_clock_hour_uses_the_timetable():
    assert list(clock_hour([1159, 1200, 1759, 1800, 5, 2400])) == [11, 12, 17, 18, 0, 0]
    assert np.isnan(clock_hour([np.nan, -9999])).all()


def test_nothing_checked_or_nothing_late_gives_no_rate():
    y, day = np.zeros(4, int), np.array([1, 1, 2, 2])
    r = found_in_top(y, day, np.arange(4.), .5)
    assert r["checked"] == 2 and r["recall"] is None and found_in_top(y, day, np.arange(4.), 0)["precision"] is None
