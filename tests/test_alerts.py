import numpy as np

from src.alerts import Policy


def days(n=400, count=20, seed=0):
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(1, count + 1), n)
    return rng.normal(size=n * count), day, (day + 1) * 1440 + rng.integers(0, 1380, n * count)


def test_allowance_is_kept_and_mostly_used():
    policy = Policy(*days(), .1)
    score, day, cut = days(seed=1)
    flag, allowed = policy.run(score, day, cut)
    sent = np.array([flag[day == d].sum() for d in allowed])
    assert (sent <= 40).all() and set(allowed.values()) == {40} and sent.mean() > 30
    assert score[flag].mean() > 1  # it still finds high scores


def test_later_scores_never_change_an_earlier_decision():
    policy = Policy(*days(), .1)
    score, day, cut = days(seed=2)
    flag, _ = policy.run(score, day, cut)
    now = (day == 5) & (cut <= 6 * 1440 + 700)
    changed = score.copy()
    changed[~now & (day >= 5)] = 9.
    again, _ = policy.run(changed, day, cut)
    assert np.array_equal(flag[now | (day < 5)], again[now | (day < 5)])


def test_zero_allowance_sends_nothing():
    flag, allowed = Policy(*days(), .001).run(*days(seed=3))
    assert flag.sum() == 0 and set(allowed.values()) == {0}
