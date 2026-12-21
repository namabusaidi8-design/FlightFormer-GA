"""Schedule-only congestion. Raw schedule is a proxy for the advance timetable."""
import os
from pathlib import Path
import hashlib

import polars as pl

from src.data.pipeline import load_config, normalize_airport_identifiers
from src.data.policy import RAW_SHA256, verify_split

CONFIG = "configs/features.yaml"
C = pl.col


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    cfg = load_config(CONFIG)
    paths = load_config(cfg["source"])
    verify_split(paths["split_file"])
    for name, expected in (("raw_flights", RAW_SHA256),
                           ("processed_flights", cfg["flights_sha256"]),
                           ("numeric_airport_lookup", cfg["lookup_sha256"])):
        if digest(paths[name]) != expected:
            raise ValueError(f"Unexpected {name} hash")
    return cfg, paths


def minutes(name):
    return C(name) // 100 * 60 + C(name) % 100


def calendar(frame):
    # Local scheduled clocks plus elapsed duration identify the nearest day.
    # GUM/HNL spans the date line, unlike all other routes in this source.
    dep = minutes("SCHEDULED_DEPARTURE")
    arr = minutes("SCHEDULED_ARRIVAL")
    offset = (C("DESTINATION_AIRPORT") == "GUM").cast(pl.Int32) - (
        C("ORIGIN_AIRPORT") == "GUM").cast(pl.Int32)
    shift = (dep + C("SCHEDULED_TIME").fill_null(0) + 1200 * offset - arr + 720) // 1440
    day = pl.date(2015, C("MONTH"), C("DAY")).dt.ordinal_day().cast(pl.Int32)
    return frame.with_columns(
        day.alias("DAY_OF_YEAR"), (dep // 60).cast(pl.Int8).alias("DEP_HOUR"),
        (arr // 60 % 24).cast(pl.Int8).alias("ARR_HOUR"),
        (day + shift + arr // 1440).cast(pl.Int32).alias("ARR_DAY"),
    )


def prepare(root, paths):
    # Keep outcomes separate from the table exposed to Spark.
    origin = root / "departures"
    origin.mkdir(parents=True, exist_ok=True)
    source = pl.scan_csv(paths["raw_flights"], row_index_name="FLIGHT_ID",
                         schema_overrides={"ORIGIN_AIRPORT": pl.String,
                                           "DESTINATION_AIRPORT": pl.String})
    source.select("FLIGHT_ID", "MONTH", "DAY", "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL",
                  "SCHEDULED_TIME", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
                  "DEPARTURE_DELAY").sink_parquet(root / "raw.parquet")
    arrivals = []
    for month in range(1, 13):
        raw = (
            pl.scan_parquet(root / "raw.parquet").filter(C("MONTH") == month).collect())
        data = calendar(normalize_airport_identifiers(raw, paths["numeric_airport_lookup"]))
        data.select("ORIGIN_AIRPORT", "DAY_OF_YEAR", "DEP_HOUR").write_parquet(
            origin / f"{month}.parquet")
        data.select("FLIGHT_ID", "DEPARTURE_DELAY").write_parquet(root / f"delay{month}.parquet")
        arrivals.append(data.group_by("DESTINATION_AIRPORT", "ARR_DAY", "ARR_HOUR").len())
    pl.concat(arrivals).group_by("DESTINATION_AIRPORT", "ARR_DAY", "ARR_HOUR").agg(
        C("len").sum().alias("ARRIVALS_HOUR")).write_parquet(root / "arrivals.parquet")


def departures(root):
    from pyspark.sql import SparkSession, Window, functions as F

    java = Path("data/temurin21/jdk-21.0.13.1+2-jre")
    if java.exists():
        os.environ["JAVA_HOME"] = str(java.resolve())
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    spark = (SparkSession.builder.master("local[2]").appName("FlightFormerSchedules")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    try:
        window = Window.partitionBy("ORIGIN_AIRPORT", "DAY_OF_YEAR")
        total = 0
        for month in range(1, 13):
            schedule = spark.read.parquet((root / "departures" / f"{month}.parquet").resolve().as_uri())
            counts = schedule.groupBy("ORIGIN_AIRPORT", "DAY_OF_YEAR", "DEP_HOUR").agg(
                F.count("*").alias("DEPARTURES_HOUR")).withColumn(
                "DEPARTURES_DAY", F.sum("DEPARTURES_HOUR").over(window))
            table = pl.from_arrow(counts.toArrow())
            total += table["DEPARTURES_HOUR"].sum()
            table.write_parquet(root / f"counts{month}.parquet")
        if total != 5819079:
            raise ValueError(f"Schedule size {total}")
        print(f"Spark {spark.version}: {total} scheduled departures", flush=True)
    finally:
        spark.stop()
