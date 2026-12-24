import numpy as np
import polars as pl
import pytest

from src.data.pipeline import load_config
from src.scalability import CONFIG, EXTENDED, TOTAL, SPLIT, LOG, design, sample_order, checksum
from src.hybrid import load
from src.report_scalability import MEASURES, summarize


def test_scaling_grid():
    cfg = load_config(CONFIG)
    runs = list(design(cfg))
    assert len(set(runs)) == len(runs) == 36
    for model in cfg["models"]:
        for seed in cfg["seeds"]:
            sizes = [n for name,n,s in runs if (name,s) == (model,seed)]
            assert sizes == [100000, 1000000, EXTENDED if model=="extended" else TOTAL]


@pytest.mark.parametrize("extended", [False, True])
def test_nested_cohorts(extended):
    order = sample_order(extended, 42)
    assert np.array_equal(np.sort(order), np.arange(EXTENDED if extended else TOTAL))
    assert np.isin(order[:100000], order[:1000000]).all()
    if not extended:
        assert np.count_nonzero(order[:100000] < SPLIT) == 80000
    assert checksum(order) == checksum(sample_order(extended, 42))
    assert checksum(order[:100000]) != checksum(sample_order(extended, 43)[:100000])


def test_sample_spread():
    rows = pl.DataFrame([dict(model="M5",data_size=100000,selected_features=174,
                              transformer_seconds=20.,extraction_seconds=1.,search_seconds=0.,
                              **{metric:score for metric in MEASURES}) for score in [0.1,0.2,0.3]])
    summary = summarize(rows)
    assert summary["AP_mean"][0] == pytest.approx(0.2)
    assert summary["AP_sd"][0] == pytest.approx(0.1)
    assert summary["seeds"][0] == 3


@pytest.mark.skipif(not (LOG/"design.json").exists(), reason="Run the scalability grid first")
def test_pinned_ga_is_in_smallest_sample():
    ga = load("results/metrics/phase5/M8_search.json")
    order = np.sort(sample_order(False, load_config(CONFIG)["sampling_seed"])[:100000])
    ids = pl.read_parquet("data/processed/splits.parquet").filter(
        pl.col("SPLIT").is_in(["ga_fit","ga_score"]))["FLIGHT_ID"].to_numpy()[order]
    assert [checksum(ids[:80000]), checksum(ids[80000:])] == ga["sample_sha256"]


@pytest.mark.skipif(not (LOG/"decisions.json").exists(), reason="Generate the report first")
def test_published_scalability_results():
    rows = pl.read_csv("results/tables/scalability_runs.csv")
    table = pl.read_csv("results/tables/scalability.csv", schema_overrides={"seeds": pl.UInt32})
    cfg = load_config(CONFIG)
    assert sorted(rows.select("model", "data_size", "seed").rows()) == sorted(design(cfg))
    assert rows["score_rows"].unique().to_list() == [934540]
    assert table.height == 12 and table["seeds"].to_list() == [3]*12
    assert len(load(LOG/"decisions.json")) == 32
    shared = rows.filter(pl.col("model") != "extended")
    assert shared.group_by("data_size").agg(
        pl.col("training_sha256").n_unique())["training_sha256"].max() == 1
    for row in rows.iter_rows(named=True):
        raw = load(LOG/(row["run_id"]+".json"))
        assert row["end_to_end_seconds"] == pytest.approx(sum(
            raw[k] for k in ["transformer_seconds","extraction_seconds","search_seconds","train_time_seconds"]))
        assert row["AP"] == raw["AP"] and row["F1"] == raw["F1"]
        assert row["predictions_per_second"] == pytest.approx(934540/row["inference_seconds"])
    from polars.testing import assert_frame_equal
    assert_frame_equal(table, summarize(rows))
