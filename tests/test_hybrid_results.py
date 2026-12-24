import polars as pl
import pytest

from src.hybrid import LOG, load
from src.report_hybrid import verify


@pytest.mark.skipif(not (LOG/"comparison.json").exists(), reason="Run the Phase 5 report first")
def test_saved_controls_and_matching_flights():
    baseline = load("results/metrics/phase3/xgboost_matched_test.json")
    reference = pl.read_parquet(baseline["predictions_path"],
                               columns=["FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED"])
    params = load("results/metrics/phase3/xgboost_matched.json")["params"]
    masks = load(LOG/"masks.json")["masks"]
    masks["M5"] = list(range(174))
    assert len(masks) == 13
    report = load(LOG/"comparison.json")
    rows = pl.read_csv("results/tables/phase5.csv")
    assert set(rows["model"]) == set(masks)
    ap = rows.filter(pl.col("model").str.starts_with("M7-"))["AP"]
    assert report["mean_and_sample_sd"]["AP"] == pytest.approx([ap.mean(), ap.std(ddof=1)])
    for key in ["M5", "M6", "M8", "M7-01"]:
        row = verify(key, masks[key], reference, params)
        assert row["AP"] == pytest.approx(rows.filter(pl.col("model")==key)["AP"].item())
    assert report["m8_minus_matched"] == pytest.approx(load(LOG/"M8.json")["AP"] - baseline["AP"])
