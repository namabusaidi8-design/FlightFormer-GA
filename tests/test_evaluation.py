from dataclasses import FrozenInstanceError

import numpy as np
import polars as pl
import pytest

from src.evaluation.harness import Decision, infer, metrics, predictions, select
from src.evaluate_baseline import validate_saved


def example():
    return pl.DataFrame({"FLIGHT_ID": [11, 20, 25, 30], "MONTH": [10]*4, "DAY": [1, 2, 2, 4],
                         "SPLIT": ["validation"]*4, "IS_DELAYED": [0, 1, 0, 1]})


def test_threshold_and_tied_probabilities():
    decision = select(example(), [0.1, 0.2, 0.2, 0.4])
    assert decision.threshold == 0.2
    assert decision.validation_f1 == pytest.approx(0.8)
    assert decision.validation_ap == pytest.approx(5/6)
    with pytest.raises(FrozenInstanceError):
        decision.threshold = 0.5
    with pytest.raises(ValueError):
        select(example().with_columns(pl.lit(11).alias("MONTH")), [0, 1, 0, 1])


def test_saved_metrics_and_alignment(tmp_path):
    test = example().with_columns(pl.Series("MONTH", [11, 11, 12, 12]), pl.lit("test").alias("SPLIT"))
    decision = Decision(0.5, 1, 1)
    frame = predictions(test, [0.1, 0.4, 0.5, 0.8], decision)
    frame.write_parquet(tmp_path / "pred.parquet")
    saved = pl.read_parquet(tmp_path / "pred.parquet")
    validate_saved(saved, test["FLIGHT_ID"], decision)
    result = metrics(saved)
    assert result["AP"] == pytest.approx(5/6)
    assert result["ROC_AUC"] == 0.75
    for key in ["accuracy", "F1", "recall", "precision"]:
        assert result[key] == 0.5
    for invalid in [saved.reverse(), saved.drop("DAY"),
                    saved.with_columns(pl.lit(1).alias("prediction"))]:
        with pytest.raises(ValueError):
            validate_saved(invalid, test["FLIGHT_ID"], decision)


def test_harness_separates_labels():
    class Fake:
        def predict(self, frame, config):
            assert frame.columns == ["MONTH", "DAY"]
            return np.full(frame.height, config["score"])

    meta, p, _ = infer(Fake(), [example().head(2), example().tail(2)], {"score": 0.1})
    assert meta["FLIGHT_ID"].equals(example()["FLIGHT_ID"])
    assert np.all(p == 0.1)


@pytest.mark.parametrize("p", [[1, 0], [1, 0, 0, np.nan], [-1, 0, 0, 1]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        select(example(), p)
