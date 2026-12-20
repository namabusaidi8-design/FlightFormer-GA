"""Optional integration checks against the downloaded 2015 files."""
from pathlib import Path
from zipfile import ZipFile

import polars as pl
import pytest

from src.data.pipeline import SCHEDULE, read_numeric_airport_map


@pytest.mark.parametrize("rows", ["", "123,AAA\n123,BBB", "123,123", "ABC,ATL", "123,"])
def test_bad_crosswalk(tmp_path, rows):
    path = tmp_path / "map.csv"
    path.write_text("AIRPORT_ID,IATA_CODE\n" + rows)
    with pytest.raises(ValueError):
        read_numeric_airport_map(path)


@pytest.mark.skipif(not Path("data/raw/bts_201510.zip").exists(), reason="Requires local BTS archive")
def test_real_partitions_and_airports():
    clean = pl.read_parquet("data/processed/flights.parquet")
    splits = pl.read_parquet("data/processed/splits.parquet")
    assert set(clean.columns) == SCHEDULE | {"FLIGHT_ID", "SPLIT", "IS_DELAYED"}
    assert clean.height == clean["FLIGHT_ID"].n_unique() == 5729195
    assert clean.select(splits.columns).equals(splits)
    labels = ["train_transformer"] * 6 + ["ga_fit"] * 2 + ["ga_score", "validation", "test", "test"]
    assert clean["SPLIT"].equals(clean["MONTH"].replace_strict(dict(enumerate(labels, 1))))
    with ZipFile("data/raw/bts_201510.zip") as z:
        csv, = [name for name in z.namelist() if name.lower().endswith(".csv")]
        bts = pl.read_csv(z.read(csv), infer_schema=False, columns=[
            "Origin", "Dest", "OriginAirportID", "DestAirportID", "Cancelled", "DepDelay"
        ])
    reference = bts.filter(
        (pl.col("Cancelled").cast(pl.Float64) == 0) & pl.col("DepDelay").is_not_null()
    ).select("Origin", "Dest")
    airports = ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
    counts = clean.filter(pl.col("MONTH") == 10).select(airports)
    reference.columns = airports
    assert counts.height == 483711
    assert counts.group_by(airports).len().sort(airports).equals(
        reference.group_by(airports).len().sort(airports))
    raw = pl.read_csv("data/raw/flights.csv", columns=airports)
    for field, side in zip(airports, ["Origin", "Dest"]):
        pairs = bts.select(side + "AirportID", side).unique()
        mapping = dict(pairs.iter_rows())
        values = raw[field].gather(clean["FLIGHT_ID"])
        assert clean[field].equals(values.replace_strict(mapping, default=values))

