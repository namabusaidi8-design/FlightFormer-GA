"""What is known a few hours before departure: inbound aircraft and recent airport delays.

This is a different prediction task from the approved day-ahead one. Report it separately.
Assumption to state in the report: TAIL_NUMBER is the aircraft that actually flew, so a
late aircraft swap may not have been known at the cutoff.
"""
import numpy as np
import polars as pl

C = pl.col
RAW_COLUMNS = ["MONTH", "DAY", "AIRLINE", "TAIL_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
               "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL", "SCHEDULED_TIME",
               "DEPARTURE_DELAY", "ARRIVAL_DELAY"]
WINDOW = 180
SPAN = 10_000_000  # larger than the number of minutes in a year


def clock(name):
    return C(name) // 100 * 60 + C(name) % 100


def recent(frame, keys, cutoff):
    """Departures that had already left in the three hours up to each flight's cutoff."""
    ids = frame.select(pl.struct(keys).rank("dense")).to_series().to_numpy().astype(np.int64)
    delay = frame["DEPARTURE_DELAY"].to_numpy().astype(np.float64)
    left = np.isfinite(delay)
    stamp = ids[left] * SPAN + frame["DEP"].to_numpy()[left] + delay[left].astype(np.int64)
    order = np.argsort(stamp, kind="stable")
    stamp, value = stamp[order], delay[left][order]
    total = np.concatenate(([0.0], np.cumsum(value)))
    late = np.concatenate(([0.0], np.cumsum(value >= 15)))
    end = np.searchsorted(stamp, ids * SPAN + cutoff, side="right")
    start = np.searchsorted(stamp, ids * SPAN + cutoff - WINDOW, side="right")
    n = end - start
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, (late[end] - late[start]) / n, (total[end] - total[start]) / n


def features(raw, horizon_hours):
    """One row per raw flight. FLIGHT_ID is the zero-based source row, as in features_v1.

    Times are local minutes. Every comparison is between events on one airport's clock.
    """
    year = C("YEAR") if "YEAR" in raw.columns else pl.lit(2015)
    day = (pl.date(year, C("MONTH"), C("DAY")) - pl.date(2014, 12, 31)).dt.total_days().cast(pl.Int64)
    frame = raw.with_row_index("FLIGHT_ID").with_columns(
        (day * 1440 + clock("SCHEDULED_DEPARTURE")).alias("DEP"),
        clock("SCHEDULED_ARRIVAL").alias("ARR_CLOCK"),
        pl.col("ORIGIN_AIRPORT", "DESTINATION_AIRPORT").cast(pl.String))
    frame = frame.sort("TAIL_NUMBER", "DEP", "FLIGHT_ID")
    before = lambda name: C(name).shift(1).over("TAIL_NUMBER")
    linked = C("TAIL_NUMBER").is_not_null() & (before("DESTINATION_AIRPORT") == C("ORIGIN_AIRPORT"))
    gap = (C("DEP") - before("ARR_CLOCK")) % 1440
    frame = frame.with_columns(
        pl.when(linked & (gap <= 720)).then(gap).alias("TURNAROUND"),
        before("ARRIVAL_DELAY").alias("PREV_ARR_DELAY"),
        before("DEPARTURE_DELAY").alias("PREV_DEP_DELAY"),
        before("SCHEDULED_TIME").alias("PREV_DURATION"))
    cut = C("DEP") - horizon_hours * 60
    arrival = C("DEP") - C("TURNAROUND")  # previous leg's scheduled arrival, origin clock
    departure = arrival - C("PREV_DURATION")  # its scheduled departure, same clock
    arrived = (arrival + C("PREV_ARR_DELAY") <= cut).fill_null(False)
    departed = (departure + C("PREV_DEP_DELAY") <= cut).fill_null(False)
    frame = frame.with_columns(
        pl.when(C("TURNAROUND").is_not_null()).then(arrived).alias("INBOUND_ARRIVED"),
        pl.when(arrived).then(C("PREV_ARR_DELAY")).alias("INBOUND_ARR_DELAY"),
        pl.when(departed & ~arrived).then(C("PREV_DEP_DELAY")).alias("INBOUND_DEP_DELAY"),
        # Scheduled to have left by the cutoff but still on the ground.
        pl.when(~departed & ~arrived & (departure < cut)).then(cut - departure)
        .alias("INBOUND_OVERDUE"))
    cutoff = frame["DEP"].to_numpy() - horizon_hours * 60
    extra = {}
    for name, keys in (("ORIGIN", ["ORIGIN_AIRPORT"]), ("CARRIER", ["ORIGIN_AIRPORT", "AIRLINE"])):
        n, rate, mean = recent(frame, keys, cutoff)
        extra.update({f"{name}_N_3H": n.astype(np.float32), f"{name}_RATE_3H": rate,
                      f"{name}_MEAN_3H": mean})
    names = ["TURNAROUND", "INBOUND_ARRIVED", "INBOUND_ARR_DELAY", "INBOUND_DEP_DELAY",
             "INBOUND_OVERDUE"]
    return frame.select("FLIGHT_ID", pl.col(names).cast(pl.Float32)).with_columns(
        *[pl.Series(k, v, dtype=pl.Float32) for k, v in extra.items()]).sort("FLIGHT_ID")
