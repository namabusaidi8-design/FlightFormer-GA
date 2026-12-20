import polars as pl
import pytest
import tempfile
from pathlib import Path

from src.data.pipeline import (
    LEAKAGE_COLUMNS,
    audit_airports,
    build_processed_flights,
    month_partition,
    write_split_file,
)


def test_leakage_columns_are_blocked():
    expected = {
        "DEPARTURE_TIME",
        "DEPARTURE_DELAY",
        "WHEELS_OFF",
        "TAXI_OUT",
        "AIR_TIME",
        "ELAPSED_TIME",
        "ARRIVAL_TIME",
        "ARRIVAL_DELAY",
        "TAXI_IN",
        "WHEELS_ON",
        "AIR_SYSTEM_DELAY",
        "SECURITY_DELAY",
        "AIRLINE_DELAY",
        "LATE_AIRCRAFT_DELAY",
        "WEATHER_DELAY",
        "CANCELLED",
        "CANCELLATION_REASON",
        "DIVERTED",
    }
    assert LEAKAGE_COLUMNS == expected


def test_leakage_guard_rejects_features():
    from src.data.pipeline import assert_no_leakage

    with pytest.raises(ValueError, match="ARRIVAL_DELAY"):
        assert_no_leakage(["DISTANCE", "ARRIVAL_DELAY"])


def test_target_and_cancellation_cleaning():
    frame = pl.DataFrame(
        {
            "MONTH": [1, 1, 2, 2],
            "CANCELLED": [0, 1, 0, 0],
            "DEPARTURE_DELAY": [14.0, 30.0, 15.0, None],
            "TAIL_NUMBER": ["N1", "N2", "N3", "N4"],
        }
    )
    clean = build_processed_flights(frame)
    assert clean["IS_DELAYED"].to_list() == [0, 1]
    assert clean["SPLIT"].to_list() == ["train_transformer", "train_transformer"]
    assert clean["FLIGHT_ID"].to_list() == [0, 2]
    assert not LEAKAGE_COLUMNS.intersection(clean.columns)
    assert "TAIL_NUMBER" not in clean.columns


@pytest.mark.parametrize(
    ("month", "expected"),
    [
        (6, "train_transformer"),
        (7, "ga_fit"),
        (8, "ga_fit"),
        (9, "ga_score"),
        (10, "validation"),
        (11, "test"),
        (12, "test"),
    ],
)
def test_month_partitions(month, expected):
    assert month_partition(month) == expected


def test_airport_lookup_audit():
    frame = pl.DataFrame(
        {
            "MONTH": [1, 1],
            "ORIGIN_AIRPORT": ["ATL", "999"],
            "DESTINATION_AIRPORT": ["LAX", "ATL"],
        }
    )
    with tempfile.TemporaryDirectory() as directory:
        lookup = Path(directory) / "airports.csv"
        lookup.write_text("IATA_CODE,AIRPORT\nATL,Hartsfield\nLAX,Los Angeles\n", encoding="utf-8")
        audit = audit_airports(frame, lookup)
    assert audit["iata_lookup_available"] is True
    assert audit["unmapped_iata_origin_airport_count"] == 0
    assert audit["unmapped_iata_destination_airport_count"] == 0
    assert audit["numeric_origin_airport_row_count"] == 1
    assert audit["numeric_origin_airport_unique_count"] == 1
    assert audit["numeric_lookup_available"] is False
    assert audit["unmapped_numeric_origin_airport_ids"] == ["999"]


def test_numeric_airport_ids_are_normalized(tmp_path):
    lookup = tmp_path / "airport_ids.csv"
    lookup.write_text(
        "AIRPORT_ID,IATA_CODE\n10397,ATL\n14006,PBI\n", encoding="utf-8"
    )
    frame = pl.DataFrame(
        {
            "MONTH": [10, 10],
            "CANCELLED": [0, 0],
            "DEPARTURE_DELAY": [0.0, 20.0],
            "ORIGIN_AIRPORT": ["10397", "PBI"],
            "DESTINATION_AIRPORT": ["PBI", "14006"],
        }
    )

    clean = build_processed_flights(frame, lookup)

    assert clean["ORIGIN_AIRPORT"].to_list() == ["ATL", "PBI"]
    assert clean["DESTINATION_AIRPORT"].to_list() == ["PBI", "PBI"]


def test_split_file_preserves_each_flight_partition(tmp_path):
    frame = pl.DataFrame(
        {
            "MONTH": [1, 7, 9, 10, 11],
            "CANCELLED": [0, 0, 0, 0, 0],
            "DEPARTURE_DELAY": [0, 15, 2, 20, 4],
        }
    )
    clean = build_processed_flights(frame)
    split_path = tmp_path / "splits.parquet"

    write_split_file(split_path, clean)

    saved = pl.read_parquet(split_path)
    assert saved.columns == ["FLIGHT_ID", "SPLIT"]
    assert saved["FLIGHT_ID"].to_list() == clean["FLIGHT_ID"].to_list()
    assert saved["SPLIT"].to_list() == clean["SPLIT"].to_list()
