import json
from datetime import date, timedelta

import numpy as np
import polars as pl

from src import improve
from src.features.pipeline import CATEGORIES, FEATURES


def table(rows=6000, seed=0):
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(1, 366, rows))
    dates = [date(2015, 1, 1) + timedelta(days=int(d) - 1) for d in day]
    month = np.array([d.month for d in dates])
    data = {name: rng.choice(["a", "b", "c"], rows) for name in CATEGORIES}
    data.update({name: rng.random(rows).astype(np.float32) for name in FEATURES
                 if name not in CATEGORIES})
    data.update(MONTH=month, DAY=np.array([d.day for d in dates], dtype=np.float32),
                DAY_OF_YEAR=day.astype(np.float32), ARR_HOUR=rng.integers(0, 24, rows).astype(np.float32),
                DEP_HOUR=rng.integers(0, 24, rows), FLIGHT_NUMBER=rng.integers(1, 30, rows))
    split = np.where(month <= 6, "train_transformer", np.where(month <= 8, "ga_fit",
             np.where(month == 9, "ga_score", np.where(month == 10, "validation", "test"))))
    return pl.DataFrame(data).with_columns(
        pl.Series("FLIGHT_ID", np.arange(rows, dtype=np.uint32)), pl.Series("SPLIT", split),
        pl.Series("IS_DELAYED", (rng.random(rows) < 0.2).astype(np.int8)))


def test_history_ignores_outcomes_after_the_lag():
    frame = table()
    changed = frame.with_columns(pl.when(pl.col("DAY_OF_YEAR") >= 200 - improve.LAG + 1)
                                 .then(1 - pl.col("IS_DELAYED")).otherwise(pl.col("IS_DELAYED"))
                                 .alias("IS_DELAYED"))
    keep = frame["DAY_OF_YEAR"] <= 200
    before = improve.history_features(frame).filter(keep)
    assert before.equals(improve.history_features(changed).filter(keep))
    assert len(before.columns) == 14


def test_history_matches_a_direct_count():
    frame = table()
    got = improve.history_features(frame)["FLIGHT_HISTORY_COUNT"]
    for i in (100, 3000, 5999):
        row = frame.row(i, named=True)
        same = frame.filter(
            (pl.col("AIRLINE") == row["AIRLINE"]) & (pl.col("FLIGHT_NUMBER") == row["FLIGHT_NUMBER"])
            & (pl.col("ORIGIN_AIRPORT") == row["ORIGIN_AIRPORT"])
            & (pl.col("DAY_OF_YEAR") <= row["DAY_OF_YEAR"] - improve.LAG))
        assert got[i] == same.height


def test_tune_then_test(tmp_path):
    path, out = tmp_path / "features.parquet", tmp_path / "out"
    table().write_parquet(path)
    args = ["--features", str(path), "--out", str(out), "--no-verify",
            "--max-rounds", "5", "--bootstrap", "5"]
    improve.main(["tune", *args])
    improve.main(["test", *args])
    result = json.loads((out / "test.json").read_text())
    assert set(result) >= {"reference", "improved", "ap_gain", "ap_gain_95ci"}


def test_pick_matches_direct_encoding():
    frame = improve.add_month_cycle(table(500))
    vocab = {c: {v: i for i, v in enumerate(frame[c].unique().sort().to_list()[1:])}
             for c in CATEGORIES}
    every = FEATURES + ["MONTH_SIN", "MONTH_COS"]
    x = improve.encode(frame, every, vocab, 100.0, True)
    for native in (True, False):
        np.testing.assert_array_equal(
            improve.pick(x, every, improve.CALENDAR, native),
            improve.encode(frame, improve.CALENDAR, vocab, 100.0, native))
