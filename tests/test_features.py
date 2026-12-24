import json
from pathlib import Path

import polars as pl
import pytest

from src.features.history import availability, build, lookup, summarize
from src.features.pipeline import FEATURES, META, validate
from src.features.sanity import Encoder
from src.features.schedule import C, calendar, digest


def history(delays):
    data = pl.DataFrame(dict(AIRLINE=["A", "B", "A", "A", "C"],
                             DAY_OF_YEAR=[1, 1, 2, 3, 20], SCHEDULED_DEPARTURE=[900]*5,
                             DEPARTURE_DELAY=delays)).with_columns(
        availability(), (C("DEPARTURE_DELAY") >= 15).cast(pl.Int8).alias("IS_DELAYED"),
        pl.lit("all").alias("GLOBAL"))
    prior = build(summarize(data, "GLOBAL"), "GLOBAL", 20)[1]
    values = build(summarize(data, "AIRLINE"), "AIRLINE", 20, prior)
    return lookup(pl.DataFrame({"AIRLINE": ["A", "A", "C", "A", "A"],
                                "DAY_OF_YEAR": [2, 4, 4, 10, 34]}), "AIRLINE", values)


def test_history_hand_calculation_and_no_future_information():
    actual = history([30, 0, 0, 15, 60])
    assert actual.row(0) == (0, 0, 0, 0)
    # D=4: A has one delay in two flights. Overall one in three, mean 10.
    rate = (1 + 20/3) / 22
    assert actual.row(1) == pytest.approx((rate, (30+20*10)/22, rate, rate))
    assert actual.row(2) == pytest.approx((1/3, 10, 1/3, 1/3))
    assert actual[3, "AIRLINE_RATE_7D"] == pytest.approx(0.5)
    assert actual[4, "AIRLINE_RATE_30D"] == pytest.approx(1.0)
    assert actual.head(3).equals(history([30, 0, 0, 0, -1]).head(3))


def test_late_outcomes_deferred_and_midnight_boundary():
    df = pl.DataFrame({"DAY_OF_YEAR": [1]*4, "SCHEDULED_DEPARTURE": [2350]*4,
                       "DEPARTURE_DELAY": [10, 11, 1450, 1451]})
    assert df.select(availability()).to_series().to_list() == [3, 4, 4, 5]


def test_arrival_day_and_international_date_line():
    frame = pl.DataFrame(dict(MONTH=[1]*4, DAY=[2]*4, SCHEDULED_DEPARTURE=[2300, 2200, 1400, 700],
                             SCHEDULED_ARRIVAL=[2400, 100, 1800, 1800],
                             SCHEDULED_TIME=[60, 180, 480, 420],
                             ORIGIN_AIRPORT=["AAA", "BBB", "HNL", "GUM"],
                             DESTINATION_AIRPORT=["BBB", "AAA", "GUM", "HNL"]))
    result = calendar(frame)
    assert result["ARR_DAY"].to_list() == [3, 3, 3, 1]
    assert result["ARR_HOUR"].to_list() == [0, 1, 18, 18]


@pytest.mark.parametrize("field", META + ["ARRIVAL_DELAY", "TAIL_NUMBER", "READY", "DEPARTURE_DELAY"])
def test_matrix_rejects_outcomes_and_metadata(field):
    with pytest.raises(ValueError):
        validate(FEATURES + [field])


def test_fit_only_on_train():
    frame = pl.DataFrame({c: [1, 3] for c in FEATURES})
    fitted = Encoder().fit(frame)
    new = frame.with_columns(pl.lit(7).alias("AIRLINE"), pl.lit(None).alias("SCHEDULED_TIME"))
    matrix = fitted.transform(new)
    assert matrix[0, FEATURES.index("AIRLINE")] == 0
    assert matrix[0, FEATURES.index("SCHEDULED_TIME")] == 2
    assert 7 not in fitted.vocab["AIRLINE"]


@pytest.mark.skipif(not Path("data/processed/features_v1.parquet").exists(), reason="Run Phase 2 first")
def test_real_table_and_alignment():
    meta = json.loads(Path("results/metrics/features_v1.json").read_text())
    assert digest(meta["path"]) == meta["sha256"]
    data = pl.scan_parquet(meta["path"])
    validate(data.collect_schema().names()[3:])
    assert data.select(META).collect().equals(pl.read_parquet(
        "data/processed/flights.parquet", columns=META))



@pytest.mark.skipif(not all(Path(p).is_file() for p in [
    "data/raw/flights.csv", "data/processed/features_v1.parquet"
]), reason="Requires raw flights and Phase 2 features")
def test_january_history_against_raw_flights():
    data = pl.scan_parquet("data/processed/features_v1.parquet")
    row = data.filter(C("DAY_OF_YEAR") == 10).head(1).collect().row(0, named=True)
    raw = pl.scan_csv("data/raw/flights.csv").filter((C("MONTH") == 1) & (C("DAY") <= 10)).select(
        "DAY", "ORIGIN_AIRPORT", "SCHEDULED_DEPARTURE", "CANCELLED", "DEPARTURE_DELAY").collect()
    origin = C("ORIGIN_AIRPORT") == row["ORIGIN_AIRPORT"]
    scheduled = raw.filter((C("DAY") == 10) & origin)
    assert row["DEPARTURES_DAY"] == scheduled.height
    assert row["DEPARTURES_HOUR"] == scheduled.filter(
        C("SCHEDULED_DEPARTURE") // 100 == row["DEP_HOUR"]).height
    minute = C("SCHEDULED_DEPARTURE") // 100 * 60 + C("SCHEDULED_DEPARTURE") % 100
    past = raw.filter((C("DAY") <= 8) & (C("CANCELLED") == 0) &
                      (minute + C("DEPARTURE_DELAY") <= (9 - C("DAY")) * 1440))
    for field, first in [("RATE", 1), ("RATE_7D", 2), ("RATE_30D", 1)]:
        ref = past.filter(C("DAY") >= first)
        local = ref.filter(origin)
        prior = (ref["DEPARTURE_DELAY"] >= 15).mean()
        expected = ((local["DEPARTURE_DELAY"] >= 15).sum() + 20 * prior) / (local.height + 20)
        assert row["ORIGIN_AIRPORT_" + field] == pytest.approx(expected)
