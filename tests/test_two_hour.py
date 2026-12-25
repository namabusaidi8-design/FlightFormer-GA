import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, f1_score

from src.two_hour_compare import best_f1, bootstrap, confusion, thresholds
from src.two_hour_hybrid import bands


def test_thresholds_and_confusion():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < .2).astype(int)
    p = np.clip(y * .2 + rng.random(2000) * .8, 0, 1)
    cuts = thresholds(y, p)
    result = confusion(y, p >= cuts["best_f1"])
    assert np.isclose(result["f1"], f1_score(y, p >= cuts["best_f1"])) and np.isclose(result["f1"], best_f1(y, p))
    assert result["TP"] + result["FP"] + result["FN"] + result["TN"] == 2000
    assert confusion(y, p >= cuts["recall_70"])["recall"] >= .7


def test_missing_values_get_their_own_band():
    frame = pl.DataFrame({"x": [None, float("nan"), 5., 50.]}).select(bands("x", [10], "b"))
    assert frame["b"].to_list() == [0, 0, 1, 2]


def test_identical_models_show_no_difference():
    rng = np.random.default_rng(0)
    y, p, day = rng.integers(0, 2, 500), rng.random(500), rng.integers(0, 10, 500)
    out = bootstrap(y, day, [("a", ("b",))], {"a": (p, .5), "b": (p, .5)}, 5)
    assert out["a - b"]["ap_95ci"] == [0, 0]
    assert average_precision_score(y, p) > 0
