"""Daily event accounting. A group index is only a join key, never a predictor."""
import numpy as np
import polars as pl

from .schedule import C, minutes

GROUPS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "ROUTE"]
STATS = ["RATE", "MEAN_MINUTES", "RATE_7D", "RATE_30D"]


def availability():
    # Use UTC-11, the latest possible origin clock, plus 60 min publication lag.
    # At noon UTC on D-1 this permits local departures up to midnight.
    elapsed = minutes("SCHEDULED_DEPARTURE") + C("DEPARTURE_DELAY")
    extra = pl.max_horizontal(0, (elapsed - 1) // 1440)
    return (C("DAY_OF_YEAR") + 2 + extra).cast(pl.Int32).alias("READY")


def summarize(frame, key):
    return frame.group_by(key, "DAY_OF_YEAR", "READY").agg(
        pl.len().alias("N"), C("IS_DELAYED").cast(pl.Int64).sum().alias("Y"),
        C("DEPARTURE_DELAY").sum().alias("MINUTES"))


def build(events, key, smoothing, prior=None):
    names = events[key].unique().sort().to_list()
    index = {name: i for i, name in enumerate(names)}
    rows = events[key].replace_strict(index, return_dtype=pl.Int32).to_numpy()
    start = events["READY"].to_numpy()
    day = events["DAY_OF_YEAR"].to_numpy()
    shape = (len(names), 366)
    result = np.empty((*shape, 4), dtype=np.float32)

    def total(field, length=None):
        # Enter on the first available issue date. Expire by service date,
        # even if a delayed flight entered the history late.
        delta = np.zeros(shape, dtype=np.int64)
        values = events[field].to_numpy()
        end = day + length + 2 if length else np.full(len(day), 366)
        valid = (start < end) & (start < 366)
        np.add.at(delta, (rows[valid], start[valid]), values[valid])
        expire = valid & (end < 366)
        np.subtract.at(delta, (rows[expire], end[expire]), values[expire])
        return delta.cumsum(axis=1, out=delta)

    for length, fields in [(None, [(0, "Y"), (1, "MINUTES")]),
                           (7, [(2, "Y")]), (30, [(3, "Y")])]:
        n = total("N", length)
        for slot, field in fields:
            values = total(field, length)
            if prior is None:
                # Global windows fall back to expanding history, then zero.
                result[:, :, slot] = result[:, :, 0] if length else 0
                np.divide(values, n, out=result[:, :, slot], where=n > 0)
            else:
                result[:, :, slot] = (values + smoothing * prior[:, :, slot]) / (n + smoothing)
    return index, result


def lookup(frame, key, matrix):
    index, values = matrix
    rows = frame[key].replace_strict(index, return_dtype=pl.Int32).to_numpy()
    return pl.DataFrame(values[rows, frame["DAY_OF_YEAR"].to_numpy()],
                        schema=[f"{key}_{stat}" for stat in STATS], orient="row")
