"""Rebuild the airport lookup from the official October 2015 BTS records."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

import polars as pl

URL = "https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2015_10.zip"
SHA256 = "4f689e7b9e6410bcfd5ab91235e57523087e53ef4952d7261d1f164f244f08f7"


def main():
    root = Path("data/raw")
    archive = root / "bts_201510.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Download {URL} to {archive}")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected BTS archive checksum")
    with ZipFile(archive) as source:
        name, = [n for n in source.namelist() if n.lower().endswith(".csv")]
        flights = pl.read_csv(source.read(name), infer_schema=False, columns=[
            "OriginAirportID", "Origin", "DestAirportID", "Dest"
        ])
    lookup = pl.concat([
        flights.select(pl.col(side + "AirportID").alias("AIRPORT_ID"),
                       pl.col(side).alias("IATA_CODE"))
        for side in ("Origin", "Dest")
    ]).unique().sort("AIRPORT_ID")
    codes = pl.read_csv(root / "airports.csv")["IATA_CODE"].to_list()
    if lookup["AIRPORT_ID"].n_unique() != lookup.height or not lookup["IATA_CODE"].is_in(codes).fill_null(False).all():
        raise ValueError("Conflicting BTS IDs or unrecognized codes")
    lookup.write_csv(root / "bts_airport_ids.csv")
    print(f"{lookup.height} airport IDs from {flights.height} BTS flights")


if __name__ == "__main__":
    main()
