import numpy as np

from src.evidence import Rule, found_in_top, four_groups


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
