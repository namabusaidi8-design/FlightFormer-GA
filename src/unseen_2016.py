"""Build model inputs for January-March 2016 with the 2015 definitions, then score frozen models.

    python -m src.unseen_2016 build    # rebuilds December 2015 too and checks it matches
    python -m src.unseen_2016 score    # once; see VALIDATION_PLAN_2016.md
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from src import live_features as live
from src.clean_aircraft import redact
from src.features.history import GROUPS
from src.features.pipeline import CATEGORIES
from src.improve import CALENDAR, history_features
from src.two_hour_hybrid import TOKENS

NEW = Path("data/unseen")
ORIGINAL = Path("data/two_hour")  # December is checked against the inputs before correction
C = pl.col
KEEP = ["YEAR", *live.RAW, "FLIGHT_NUMBER", "DISTANCE", "CANCELLED", "DAY_OF_WEEK"]
BTS = {"Year": "YEAR", "Month": "MONTH", "DayofMonth": "DAY", "DayOfWeek": "DAY_OF_WEEK", "Tail_Number": "TAIL_NUMBER",
       "Origin": "ORIGIN_AIRPORT", "Dest": "DESTINATION_AIRPORT", "CRSDepTime": "SCHEDULED_DEPARTURE",
       "CRSArrTime": "SCHEDULED_ARRIVAL", "CRSElapsedTime": "SCHEDULED_TIME", "DepDelay": "DEPARTURE_DELAY",
       "ArrDelay": "ARRIVAL_DELAY", "TaxiOut": "TAXI_OUT", "Cancelled": "CANCELLED", "Distance": "DISTANCE"}
TYPES = {**{c: pl.Int64 for c in KEEP}, **{c: pl.String for c in ("AIRLINE", "TAIL_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT")},
         **{c: pl.Float64 for c in ("SCHEDULED_TIME", "DEPARTURE_DELAY", "ARRIVAL_DELAY", "TAXI_OUT", "DISTANCE")}}


def read_bts(folder, months=(1, 2, 3)):
    parts = []
    for path in sorted(Path(folder).glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            frame = pl.read_csv(z.read(name), infer_schema=False, truncate_ragged_lines=True, encoding="utf8-lossy")
        # The carrier and flight number columns were renamed over the years.
        names = dict(BTS)
        names[next(c for c in ("Reporting_Airline", "UniqueCarrier", "Carrier") if c in frame.columns)] = "AIRLINE"
        names[next(c for c in ("Flight_Number_Reporting_Airline", "FlightNum") if c in frame.columns)] = "FLIGHT_NUMBER"
        frame = frame.select([C(k).alias(v) for k, v in names.items()])
        frame = frame.with_columns([(C(c).replace("", None).cast(pl.Float64).cast(t) if t != pl.String else C(c).replace("", None))
                                    for c, t in TYPES.items()]).select(KEEP)
        if frame["MONTH"][0] in months:  # other months may be in the same folder
            parts.append(frame)
    frame = pl.concat(parts)
    if frame.select((C("YEAR") != 2016).any()).item() or set(frame["MONTH"].unique()) != set(months):
        raise ValueError(f"Expected months {months} of 2016")
    return frame


def rates(events, keys, last, prior=None, smoothing=20):
    """src.features.history.build with a longer calendar: expanding, 7-day and 30-day values."""
    ids = events.select(pl.struct(keys).rank("dense")).to_series().to_numpy().astype(np.int64) - 1 if keys else np.zeros(events.height, dtype=np.int64)
    start, day = events["READY"].to_numpy(), events["DOY"].to_numpy()
    shape, result = (ids.max() + 1, last + 1), None
    y, minutes = events["LATE"].to_numpy().astype(np.int64), events["DEPARTURE_DELAY"].to_numpy().astype(np.int64)

    def total(values, length=None):
        delta = np.zeros(shape, dtype=np.int64)
        end = day + length + 2 if length else np.full(len(day), last + 1)
        ok = (start < end) & (start <= last)
        np.add.at(delta, (ids[ok], start[ok]), values[ok])
        out = ok & (end <= last)
        np.subtract.at(delta, (ids[out], end[out]), values[out])
        return delta.cumsum(axis=1)

    result = np.empty((*shape, 4), dtype=np.float32)
    ones = np.ones(len(day), dtype=np.int64)
    for length, fields in ((None, ((0, y), (1, minutes))), (7, ((2, y),)), (30, ((3, y),))):
        n = total(ones, length)
        for slot, values in fields:
            v = total(values, length)
            if prior is None:
                result[:, :, slot] = result[:, :, 0] if length else 0
                np.divide(v, n, out=result[:, :, slot], where=n > 0)
            else:
                result[:, :, slot] = (v + smoothing * prior[:, :, slot]) / (n + smoothing)
    return ids, result


def schedule(raw):
    """Calendar, congestion and category columns, following src.features.schedule and pipeline."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    clock = live.clock
    dep, arr = clock("SCHEDULED_DEPARTURE"), clock("SCHEDULED_ARRIVAL")
    offset = (C("DESTINATION_AIRPORT") == "GUM").cast(pl.Int32) - (C("ORIGIN_AIRPORT") == "GUM").cast(pl.Int32)
    shift = (dep + C("SCHEDULED_TIME").fill_null(0).cast(pl.Int64) + 1200 * offset - arr + 720) // 1440
    frame = raw.with_columns(
        (pl.date("YEAR", "MONTH", "DAY") - pl.date(2014, 12, 31)).dt.total_days().cast(pl.Int32).alias("DOY"),
        (dep // 60).cast(pl.Int8).alias("DEP_HOUR"), (arr // 60 % 24).cast(pl.Int8).alias("ARR_HOUR"),
        pl.concat_str("ORIGIN_AIRPORT", "DESTINATION_AIRPORT", separator="-").alias("ROUTE"))
    frame = frame.with_columns((C("DOY") + shift + arr // 1440).cast(pl.Int32).alias("ARR_DAY"))
    frame = frame.with_columns(
        pl.len().over("ORIGIN_AIRPORT", "DOY", "DEP_HOUR").alias("DEPARTURES_HOUR"),
        pl.len().over("ORIGIN_AIRPORT", "DOY").alias("DEPARTURES_DAY"),
        pl.len().over("DESTINATION_AIRPORT", "ARR_DAY", "ARR_HOUR").alias("ARRIVALS_HOUR"))
    holidays = USFederalHolidayCalendar().holidays("2015-01-01", "2016-12-31")
    days = sorted({(h - np.datetime64("2014-12-31")).days for h in holidays} | {185, 185 + 366})
    angle, hour, dist, month = C("DEP_HOUR") * (2 * 3.141592653589793 / 24), C("DEP_HOUR"), C("DISTANCE"), (C("MONTH") - 1) * (2 * np.pi / 12)
    return frame.with_columns(
        (C("DAY_OF_WEEK") >= 6).alias("WEEKEND"), C("DOY").is_in(days).alias("US_HOLIDAY"),
        (C("MONTH") % 12 // 3).replace_strict({0: "winter", 1: "spring", 2: "summer", 3: "fall"}).alias("SEASON"),
        (hour // 6).replace_strict({0: "night", 1: "morning", 2: "afternoon", 3: "evening"}).alias("PART_OF_DAY"),
        angle.sin().alias("HOUR_SIN"), angle.cos().alias("HOUR_COS"), month.sin().alias("MONTH_SIN"), month.cos().alias("MONTH_COS"),
        pl.concat_str("AIRLINE", "ROUTE", separator="-").alias("AIRLINE_ROUTE"),
        pl.when(dist < 500).then(pl.lit("short")).when(dist < 1500).then(pl.lit("medium")).otherwise(pl.lit("long")).alias("DISTANCE_BAND"),
        (C("DEPARTURES_HOUR") >= 30).alias("PEAK_HOUR"), C("DOY").alias("DAY_OF_YEAR"))


def build(args, months=(1, 2, 3), first=335, since=(2015, 11, 28), save=None, before=None, overlap=3):
    """first: earliest day to build. The part before the new period is compared with inputs already in use
    (month `overlap` in folder `before`)."""
    from src import shorthorizon
    save = save or NEW
    save.mkdir(parents=True, exist_ok=True)
    clean = pl.read_parquet(args.features, columns=["FLIGHT_ID", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "MONTH", *[c for c in CATEGORIES if c not in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "MONTH")]])
    old = pl.read_csv(args.raw, columns=[c for c in KEEP], schema_overrides=TYPES)
    ids = clean["FLIGHT_ID"].to_numpy()
    codes = {}
    for side in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        pairs = pl.DataFrame({"RAW": old[side].gather(ids), "CLEAN": clean[side]}).unique()
        codes.update({r: c for r, c in pairs.iter_rows() if r != c})
    old = old.select(KEEP).with_columns(C("ORIGIN_AIRPORT", "DESTINATION_AIRPORT").replace(codes))
    small = [C(c).cast(pl.Int32) for c, t in TYPES.items() if t == pl.Int64] + [C(c).cast(pl.Float32) for c, t in TYPES.items() if t == pl.Float64]
    old = old.with_columns(small)
    raw = pl.concat([old, read_bts(args.bts, months).with_columns(small)])
    size = old.height
    del old
    date = pl.date("YEAR", "MONTH", "DAY")
    recent = raw.with_row_index("ROW").filter(date >= pl.date(*since))
    ok = (C("CANCELLED") == 0) & C("DEPARTURE_DELAY").is_not_null()
    # Outcomes of the whole period feed the history; only recent rows need every column.
    eligible = raw.lazy().with_row_index("ROW").filter(ok).select(
        "ROW", "MONTH", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "DEPARTURE_DELAY",
        (date - pl.date(2014, 12, 31)).dt.total_days().cast(pl.Int32).alias("DOY"),
        (live.clock("SCHEDULED_DEPARTURE") // 60).cast(pl.Int8).alias("DEP_HOUR"), (live.clock("SCHEDULED_ARRIVAL") // 60 % 24).cast(pl.Int8).alias("ARR_HOUR"),
        pl.concat_str("ORIGIN_AIRPORT", "DESTINATION_AIRPORT", separator="-").alias("ROUTE"),
        pl.concat_str("AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", separator="-").alias("AIRLINE_ROUTE"),
        (C("DEPARTURE_DELAY") >= 15).cast(pl.Int8).alias("IS_DELAYED")).with_columns(C("DOY").alias("DAY_OF_YEAR")).collect()
    total = raw.height
    del raw
    elapsed = live.clock("SCHEDULED_DEPARTURE") + C("DEPARTURE_DELAY").cast(pl.Int64)
    eligible = eligible.with_columns((C("DOY") + 2 + pl.max_horizontal(0, (elapsed - 1) // 1440)).cast(pl.Int32).alias("READY"), C("IS_DELAYED").alias("LATE"))
    last = int(eligible["DOY"].max())
    pick = np.flatnonzero(eligible["DOY"].to_numpy() >= first)
    day = eligible["DOY"].to_numpy()[pick]
    prior = rates(eligible, [], last)[1]
    extra = {}
    for key in GROUPS:
        group, values = rates(eligible, [key], last, prior)
        for i, stat in enumerate(("RATE", "MEAN_MINUTES", "RATE_7D", "RATE_30D")):
            extra[f"{key}_{stat}"] = values[group[pick], day, i]
    history = history_features(eligible)[pick]
    # Rows to keep: December 2015 for checking, then 2016.
    rows = eligible["ROW"][pick]
    del eligible
    wanted = schedule(recent).filter(ok & (C("DOY") >= first)).with_columns((C("DEPARTURE_DELAY") >= 15).cast(pl.Int8).alias("IS_DELAYED"))
    if not wanted["ROW"].equals(rows):
        raise ValueError("Row order changed")
    wanted = pl.concat([wanted.with_columns([pl.Series(k, v) for k, v in extra.items()]), history], how="horizontal")
    place = np.searchsorted(recent["ROW"].to_numpy(), wanted["ROW"].to_numpy())
    out, legs, hours = live.build(recent.drop("ROW").select("YEAR", *live.RAW), {}, sequences=True)
    late = shorthorizon.features(recent.select("YEAR", *shorthorizon.RAW_COLUMNS), 2)
    wanted = pl.concat([wanted, late.drop("FLIGHT_ID")[place]], how="horizontal")
    names = json.loads((ORIGINAL / "schema.json").read_text())["columns"]
    train = clean.filter(C("MONTH") <= 9)
    table = np.empty((wanted.height, len(names)), dtype=np.float32)
    for i, name in enumerate(names):
        column = wanted[name]
        if name in CATEGORIES:
            known = train[name].unique().sort().to_list()
            column = column.cast(train[name].dtype).replace_strict({v: j for j, v in enumerate(known, 1)}, default=0, return_dtype=pl.Int32)
        table[:, i] = column.cast(pl.Float32).fill_null(np.nan).to_numpy()
    tokens = np.zeros((wanted.height, 8), dtype=np.int16)
    early = clean.filter(C("MONTH") <= 6)
    for i, name in enumerate(TOKENS[:8]):
        counts = early[name].value_counts().filter(C("count") >= 20)
        known = counts[name].sort().to_list()
        tokens[:, i] = wanted[name].cast(early[name].dtype).replace_strict({v: j for j, v in enumerate(known, 1)}, default=0, return_dtype=pl.Int32).to_numpy()
    arrays = dict(tabular=table, live=np.column_stack([v[place] for v in out.values()]), legs=legs[place], hours=hours[place], tokens=tokens)
    row = wanted["ROW"].to_numpy()
    if save == NEW:
        row, meta = wanted["ROW"].to_numpy(), np.load(ORIGINAL / "meta.npz")
        december = np.flatnonzero(row < size)
        match = np.searchsorted(meta["id"], row[december])
        print("December rows", len(december), "expected", int((meta["month"] == 12).sum()), "same flights", bool(np.array_equal(meta["id"][match], row[december])))
        reference, keep = ORIGINAL, row >= size
    else:  # the overlap month was built before; its aircraft inputs were hidden for suspect flights, so compare the others
        before = before or NEW
        old_meta, month = np.load(before / "meta.npz"), wanted["MONTH"].to_numpy()
        december, match = np.flatnonzero(month == overlap), np.flatnonzero(old_meta["month"] == overlap)
        same = np.array_equal(wanted["IS_DELAYED"].to_numpy()[december], old_meta["y"][match])
        print(f"Rows of 2016 month {overlap}", len(december), "expected", len(match), "same flights", same)
        fine = ~old_meta["suspect"][match]
        december, match, reference, keep = december[fine], match[fine], before, month > overlap
    report = {}
    for name, a in arrays.items():
        b = np.load(reference / f"{name}.npy", mmap_mode="r")[match]
        b = b[:, :a.shape[1]] if name == "tokens" else b
        a = a[december]
        same = (np.isclose(a.astype(np.float32), b.astype(np.float32), rtol=1e-4, atol=1e-4, equal_nan=True)).reshape(len(a), a.shape[1], -1).all(axis=2).mean(axis=0)
        report[name] = float(same.min())
        if name == "live":
            gap = np.nanmax(np.abs(a - b), axis=0), np.nanmean(np.abs(a - b), axis=0)
            print("live: largest mean difference", gap[1].max(), "for", list(out)[int(gap[1].argmax())])
        labels = names if name == "tabular" else list(out) if name == "live" else TOKENS[:8] if name == "tokens" else range(a.shape[1])
        print(name, "lowest column agreement", same.min(), [(l, round(float(s), 5)) for l, s in zip(labels, same) if s < .9999])
    arrays = {name: a[keep] for name, a in arrays.items()}
    bad = redact(arrays, names, list(out))
    for name, a in arrays.items():
        np.save(save / f"{name}.npy", a)
    kept = wanted.filter(pl.Series(keep))
    np.savez(save / "meta.npz", y=kept["IS_DELAYED"].to_numpy(), day=kept["DOY"].to_numpy(), month=kept["MONTH"].to_numpy(), suspect=bad)
    (save / "build.json").write_text(json.dumps(dict(rows=int(keep.sum()), scheduled=total - size, delayed=float(kept["IS_DELAYED"].mean()), suspect_share=float(bad.mean()), suspect_delay_rate=float(kept["IS_DELAYED"].to_numpy()[bad].mean()), december_agreement=report,
                                                   airlines=sorted(kept["AIRLINE"].unique().to_list())), indent=2))
    print((save / "build.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "score", "score-2015", "verify"])
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--bts", default="data/raw/2016")
    args = parser.parse_args()
    if args.stage == "build":
        build(args)
    else:
        from src.unseen_score import score
        score(args, only_2015=args.stage == "score-2015", verify=args.stage == "verify")


if __name__ == "__main__":
    main()
