"""Build a model-neutral table, leaving learned transforms to training."""
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from src.data.pipeline import assert_no_leakage
from .history import GROUPS, STATS, availability, build, lookup, summarize
from .schedule import CONFIG, C, calendar, departures, digest, inputs, prepare

META = ["FLIGHT_ID", "SPLIT", "IS_DELAYED"]
CATEGORIES = GROUPS + ["FLIGHT_NUMBER", "MONTH", "DAY_OF_WEEK", "DEP_HOUR",
                       "PART_OF_DAY", "SEASON", "AIRLINE_ROUTE", "DISTANCE_BAND"]
NUMERIC = ["DAY", "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL", "SCHEDULED_TIME",
           "DISTANCE", "ARR_HOUR", "WEEKEND", "US_HOLIDAY", "DAY_OF_YEAR",
           "HOUR_SIN", "HOUR_COS", "DEPARTURES_HOUR", "ARRIVALS_HOUR",
           "DEPARTURES_DAY", "PEAK_HOUR"] + [f"{k}_{s}" for k in GROUPS for s in STATS]
FEATURES = CATEGORIES + NUMERIC
WORK = Path("data/processed/phase2_work")


def validate(columns):
    assert_no_leakage(columns)
    if list(columns) != FEATURES:
        raise ValueError("Feature matrix differs from the Phase 2 allowlist")


def basic(frame):
    return calendar(frame).with_columns(
        pl.concat_str("ORIGIN_AIRPORT", "DESTINATION_AIRPORT", separator="-").alias("ROUTE"))


def derive(frame, peak):
    from pandas.tseries.holiday import USFederalHolidayCalendar

    # Observed federal holidays plus the actual Independence Day.
    holidays = USFederalHolidayCalendar().holidays("2015-01-01", "2015-12-31")
    days = sorted(set(holidays.dayofyear.tolist() + [185]))
    angle = C("DEP_HOUR") * (2 * 3.141592653589793 / 24)
    hour, dist = C("DEP_HOUR"), C("DISTANCE")
    return frame.with_columns(
        (C("DAY_OF_WEEK") >= 6).alias("WEEKEND"),
        C("DAY_OF_YEAR").is_in(days).alias("US_HOLIDAY"),
        (C("MONTH") % 12 // 3).replace_strict(
            {0: "winter", 1: "spring", 2: "summer", 3: "fall"}).alias("SEASON"),
        (hour // 6).replace_strict(
            {0: "night", 1: "morning", 2: "afternoon", 3: "evening"}).alias("PART_OF_DAY"),
        angle.sin().alias("HOUR_SIN"), angle.cos().alias("HOUR_COS"),
        pl.concat_str("AIRLINE", "ROUTE", separator="-").alias("AIRLINE_ROUTE"),
        pl.when(dist < 500).then(pl.lit("short")).when(dist < 1500)
        .then(pl.lit("medium")).otherwise(pl.lit("long")).alias("DISTANCE_BAND"),
        (C("DEPARTURES_HOUR") >= peak).alias("PEAK_HOUR"),
    ).select(*META, *CATEGORIES, pl.col(NUMERIC).cast(pl.Float32))


def month_data(paths, month):
    return basic(pl.scan_parquet(paths["processed_flights"]).filter(
        C("MONTH") == month).collect())


def histories(paths, smoothing, root):
    delayed = 0
    for m in range(1, 13):
        frame = month_data(paths, m).join(pl.read_parquet(root / f"delay{m}.parquet"),
            on="FLIGHT_ID", how="left", validate="1:1").with_columns(
            availability(), pl.lit("all").alias("GLOBAL"))
        if frame["READY"].null_count() or not frame["IS_DELAYED"].equals(
                (frame["DEPARTURE_DELAY"] >= 15).cast(pl.Int8)):
            raise ValueError("Raw outcomes do not match eligible flights")
        delayed += frame.filter(C("READY") > C("DAY_OF_YEAR") + 2).height
        for key in ["GLOBAL", *GROUPS]:
            summarize(frame, key).write_parquet(root / f"{key}-{m}.parquet")
    print(f"Deferred outcomes: {delayed}", flush=True)
    prior = build(pl.read_parquet(root / "GLOBAL-*.parquet"), "GLOBAL", smoothing)[1]
    return {k: build(pl.read_parquet(root / f"{k}-*.parquet"), k, smoothing, prior)
            for k in GROUPS}, delayed


def assemble(cfg, paths, root):
    matrices, deferred = histories(paths, cfg["smoothing"], root)
    output = Path(f"data/processed/features_{cfg['version']}.parquet")
    temp = root / "features.tmp"
    writer = None
    try:
        for m in range(1, 13):
            frame = month_data(paths, m)
            arr = pl.scan_parquet(root / "arrivals.parquet").filter(
                C("ARR_DAY").is_between(frame["ARR_DAY"].min(), frame["ARR_DAY"].max())).collect()
            frame = frame.join(pl.read_parquet(root / f"counts{m}.parquet"),
                on=["ORIGIN_AIRPORT", "DAY_OF_YEAR", "DEP_HOUR"], how="left",
                validate="m:1", maintain_order="left").join(arr,
                on=["DESTINATION_AIRPORT", "ARR_DAY", "ARR_HOUR"], how="left",
                validate="m:1", maintain_order="left")
            for key in GROUPS:
                frame = frame.hstack(lookup(frame, key, matrices[key]))
            frame = derive(frame, cfg["peak_departures"])
            validate(frame.columns[len(META):])
            required = frame.drop("SCHEDULED_TIME")
            if sum(required.null_count().row(0)) or not frame.select(
                    pl.all_horizontal(pl.col(NUMERIC).is_finite().fill_null(True)).all()).item():
                raise ValueError(f"Invalid values in month {m}")
            table = frame.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
            writer.write_table(table)
            print(f"Month {m}: {frame.height}", flush=True)
    finally:
        if writer:
            writer.close()
    saved = pl.read_parquet(temp, columns=META)
    if not saved.equals(pl.read_parquet(paths["processed_flights"], columns=META)):
        raise ValueError("Identifier, label or split mismatch")
    temp.replace(output)
    manifest = dict(version=cfg["version"], path=output.as_posix(), sha256=digest(output),
                    config_sha256=digest(CONFIG), rows=saved.height, deferred=deferred,
                    schema={k: str(v) for k, v in pl.read_parquet_schema(output).items()},
                    categorical=CATEGORIES, numeric=NUMERIC,
                    code={p.name: digest(p) for p in sorted(Path("src/features").glob("*.py"))})
    Path(f"results/metrics/features_{cfg['version']}.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    return output


def run():
    cfg, paths = inputs()
    prepare(WORK, paths)
    departures(WORK)
    return assemble(cfg, paths, WORK)
