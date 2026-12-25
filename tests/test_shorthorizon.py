import numpy as np
import polars as pl

from src import improve, shorthorizon
from tests.test_improve import table


def raw(rows=4000, seed=1):
    rng = np.random.default_rng(seed)
    hhmm = lambda: (rng.integers(0, 24, rows) * 100 + rng.integers(0, 60, rows))
    return pl.DataFrame(dict(
        MONTH=rng.integers(1, 3, rows), DAY=rng.integers(1, 4, rows),
        AIRLINE=rng.choice(["x", "y"], rows), TAIL_NUMBER=rng.choice(list("abcdefgh"), rows),
        ORIGIN_AIRPORT=rng.choice(["A", "B"], rows), DESTINATION_AIRPORT=rng.choice(["A", "B"], rows),
        SCHEDULED_DEPARTURE=hhmm(), SCHEDULED_ARRIVAL=hhmm(),
        SCHEDULED_TIME=rng.integers(30, 300, rows), DEPARTURE_DELAY=rng.integers(-20, 200, rows),
        ARRIVAL_DELAY=rng.integers(-20, 200, rows)))


def test_nothing_after_the_cutoff_is_used():
    data = raw()
    base = shorthorizon.features(data, 2)
    day = pl.date(2015, pl.col("MONTH"), pl.col("DAY")).dt.ordinal_day().cast(pl.Int64)
    timed = data.with_columns((day * 1440 + shorthorizon.clock("SCHEDULED_DEPARTURE")).alias("DEP"))
    changed_any = 0
    for i in range(0, 4000, 137):
        cut = timed["DEP"][i] - 120
        # Outcomes of anything scheduled well after this flight cannot have happened yet.
        later = pl.col("DEP") > timed["DEP"][i] + 1440
        # A departure still pending at the cutoff stays pending, however late it becomes.
        pending = (pl.col("DEP") + pl.col("DEPARTURE_DELAY")) > cut
        changed = timed.with_columns(
            pl.when(later | pending).then(pl.col("DEPARTURE_DELAY") + 5000)
            .otherwise(pl.col("DEPARTURE_DELAY")).alias("DEPARTURE_DELAY"),
            pl.when(later).then(pl.col("ARRIVAL_DELAY") + 5000)
            .otherwise(pl.col("ARRIVAL_DELAY")).alias("ARRIVAL_DELAY"))
        row = shorthorizon.features(changed, 2).row(i, named=True)
        for name, value in base.row(i, named=True).items():
            if name.startswith(("ORIGIN_", "CARRIER_")):
                assert row[name] == value or (np.isnan(row[name]) and np.isnan(value)), name
                changed_any += value == value
    assert changed_any


def test_inbound_delay_appears_only_once_it_has_happened():
    data = pl.DataFrame(dict(
        MONTH=[1, 1], DAY=[5, 5], AIRLINE=["x", "x"], TAIL_NUMBER=["n", "n"],
        ORIGIN_AIRPORT=["A", "B"], DESTINATION_AIRPORT=["B", "C"],
        SCHEDULED_DEPARTURE=[900, 1300], SCHEDULED_ARRIVAL=[1100, 1500],
        SCHEDULED_TIME=[120, 120], DEPARTURE_DELAY=[30, 0], ARRIVAL_DELAY=[25, 0]))
    early = shorthorizon.features(data, 2).row(1, named=True)  # cutoff 11:00
    assert early["INBOUND_ARR_DELAY"] is None and early["INBOUND_DEP_DELAY"] == 30
    late = shorthorizon.features(data, 1).row(1, named=True)  # cutoff 12:00, landed 11:25
    assert late["INBOUND_ARR_DELAY"] == 25 and late["TURNAROUND"] == 120
    before = shorthorizon.features(data, 5).row(1, named=True)  # cutoff 08:00
    assert before["INBOUND_ARR_DELAY"] is None and before["INBOUND_DEP_DELAY"] is None


def test_accuracy_threshold():
    y, scores = np.array([1, 0, 0, 0]), np.array([0.9, 0.5, 0.4, 0.1])
    assert improve.accuracy_threshold(y, scores) == 0.9
    assert improve.accuracy_threshold(1 - y, scores) <= 0.5
    assert improve.accuracy_threshold(np.array([0, 0, 0, 0]), scores) == 2.0


def test_full_run_with_horizon(tmp_path):
    features, source, out = tmp_path / "f.parquet", tmp_path / "raw.csv", tmp_path / "out"
    table(4000).write_parquet(features)
    raw(4000).write_csv(source)
    args = ["--features", str(features), "--raw", str(source), "--out", str(out), "--horizon", "2",
            "--no-verify", "--max-rounds", "3", "--bootstrap", "3"]
    improve.main(["tune", *args])
    improve.main(["test", *args])
    assert (out / "test.json").exists()
