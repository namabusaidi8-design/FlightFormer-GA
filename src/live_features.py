"""Richer two-hour features: airport conditions in UTC and the aircraft's earlier legs.

Every event is placed on one UTC clock. A feature for a flight leaving at time D uses only
events at or before D - 120 minutes. Cancellations are never used directly, because their
announcement time is unknown: a flight that has not left by the cutoff is simply overdue.
"""
import argparse
import heapq
from collections import defaultdict

import numpy as np
import polars as pl

from src.two_hour_hybrid import WORK

C = pl.col
RAW = ["MONTH", "DAY", "AIRLINE", "TAIL_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
       "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL", "SCHEDULED_TIME", "DEPARTURE_DELAY",
       "ARRIVAL_DELAY", "TAXI_OUT"]
CUTOFF = 120
SPAN = 10_000_000
DST = (67, 305, 438, 676)  # 8 March and 1 November 2015, 13 March and 6 November 2016 (days since 1 January 2015)


def clock(name):
    return C(name) // 100 * 60 + C(name) % 100


def offsets(frame):
    """Airport clock minus Atlanta's, from scheduled times (arrival - departure - duration).

    Airports are connected through their busiest routes first, so rare odd entries cannot decide
    an airport's zone and the result does not depend on row order.
    """
    counts = frame.filter(C("SCHEDULED_TIME") > 0).group_by("SUMMER", "O", "D", (
        (((clock("SCHEDULED_ARRIVAL") - clock("SCHEDULED_DEPARTURE") - C("SCHEDULED_TIME")) / 60).round() + 12) % 24 - 12
    ).alias("SHIFT")).len()
    result = {}
    for summer in (False, True):
        votes = defaultdict(lambda: defaultdict(int))
        for _, o, d, shift, n in counts.filter(C("SUMMER") == summer).iter_rows():
            votes[o][d, shift] += n
            votes[d][o, -shift] += n
        found, queue = {}, [(0, "ATL", 0)]
        while queue:
            _, a, zone = heapq.heappop(queue)
            if a not in found:
                found[a] = zone
                for (b, shift), n in votes[a].items():
                    if b not in found:
                        heapq.heappush(queue, (-n, b, zone + shift))
        result.update({(summer, a): v for a, v in found.items()})
    return result


class Events:
    """Counts and sums of (group, time, value) events in a window ending at the cutoff."""

    def __init__(self, group, time, values):
        ok = np.isfinite(time) & (group >= 0)
        for v in values:
            ok &= np.isfinite(v)
        stamp = group[ok].astype(np.int64) * SPAN + time[ok].astype(np.int64)
        order = np.argsort(stamp, kind="stable")
        self.stamp = stamp[order]
        self.sums = [np.concatenate(([0.], np.cumsum(v[ok][order], dtype=np.float64))) for v in values]

    def window(self, group, cutoff, minutes):
        base = group.astype(np.int64) * SPAN
        end = np.searchsorted(self.stamp, base + cutoff, side="right")
        start = np.searchsorted(self.stamp, base + cutoff - minutes, side="right")
        return end - start, [s[end] - s[start] for s in self.sums]

    def total(self, group, cutoff):
        base = group.astype(np.int64) * SPAN
        return np.searchsorted(self.stamp, base + cutoff, side="right") - np.searchsorted(self.stamp, base, side="left")


def ratio(a, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, a / np.maximum(n, 1), np.nan).astype(np.float32)


def chain(frame, cut, legs=4):
    """Walk back along the aircraft's schedule, then carry the last known delay forward."""
    n = frame.height
    order = frame.select(pl.struct("TAIL", "DEP", "ROW").rank("ordinal")).to_series().to_numpy() - 1
    seq = np.empty(n, dtype=np.int64)
    seq[order] = np.arange(n)
    tail, dep, arr, dd, ad, o, d = (frame[c].to_numpy()[seq] for c in
                                    ("TAIL", "DEP", "ARR", "DEPARTURE_DELAY", "ARRIVAL_DELAY", "OI", "DI"))
    cut = cut[seq]
    here = np.arange(n)
    linked = tail >= 0
    next_dep, next_origin = dep.copy(), o.copy()
    slack = np.zeros(n)
    known = np.full(n, np.nan)  # delay carried to this flight
    raw = np.full(n, np.nan)
    depth = np.full(n, np.nan)
    waiting = np.zeros(n, dtype=np.float32)
    previous_origin = np.full(n, -1)
    for step in range(1, legs + 1):
        j = here - step
        ok = linked & (j >= 0)
        j = np.maximum(j, 0)
        ok &= (tail[j] == tail) & (d[j] == next_origin) & (next_dep - arr[j] >= 0) & (next_dep - arr[j] <= 720)
        landed = ok & (arr[j] + ad[j] <= cut)
        left = ok & ~landed & (dep[j] + dd[j] <= cut)
        overdue = ok & ~landed & ~left & (dep[j] <= cut)
        # Time spare on the ground beyond a 35-minute turn can absorb delay.
        slack += np.where(ok, np.maximum(next_dep - arr[j] - 35, 0), 0)
        value = np.where(landed, ad[j], np.where(left, dd[j], np.where(overdue, cut - dep[j], np.nan)))
        fresh = (landed | left | overdue) & np.isnan(raw)
        raw[fresh], depth[fresh] = value[fresh], step
        carried = value - slack
        better = np.isfinite(value) & (np.isnan(known) | (carried > known))
        known[better] = carried[better]
        waiting += (ok & ~landed).astype(np.float32)
        if step == 1:
            previous_origin[ok] = o[j][ok]
        # Stop once a completed arrival is found: earlier legs are already reflected in it.
        linked = ok & ~landed
        next_dep, next_origin = dep[j], o[j]
    out = {"CHAIN_CARRIED_DELAY": known, "CHAIN_LAST_DELAY": raw, "CHAIN_DEPTH": depth,
           "CHAIN_LEGS_WAITING": waiting, "CHAIN_SLACK": slack}
    back = {k: v[order].astype(np.float32) for k, v in out.items()}
    return back, previous_origin[order]


LEG = ["EXISTS", "LANDED", "LEFT", "OVERDUE", "KNOWN_DELAY", "HOURS_BEFORE", "GROUND_TIME", "DURATION"]
HOUR = ["MEAN_DELAY", "LATE_SHARE", "FLIGHTS"]


def leg_sequence(frame, cut, legs=4, connected=False):
    """The aircraft's last four scheduled legs, newest first, as known at the cutoff.

    connected: stop at the first leg that does not end where the next one starts, or that overlaps it, as chain() does."""
    n = frame.height
    order = frame.select(pl.struct("TAIL", "DEP", "ROW").rank("ordinal")).to_series().to_numpy() - 1
    seq = np.empty(n, dtype=np.int64)
    seq[order] = np.arange(n)
    tail, dep, arr, dd, ad = (frame[c].to_numpy()[seq] for c in ("TAIL", "DEP", "ARR", "DEPARTURE_DELAY", "ARRIVAL_DELAY"))
    if connected:
        o, d = frame["OI"].to_numpy()[seq], frame["DI"].to_numpy()[seq]
        next_origin, linked = o.copy(), np.ones(n, dtype=bool)
    cut, own = cut[seq], dep
    out = np.zeros((n, legs, len(LEG)), dtype=np.float16)
    next_dep = dep
    for step in range(1, legs + 1):
        j = np.arange(n) - step
        ok = (tail >= 0) & (j >= 0)
        j = np.maximum(j, 0)
        ok &= (tail[j] == tail) & (own - dep[j] <= 1440)
        if connected:
            linked &= ok & (d[j] == next_origin) & (next_dep - arr[j] >= 0)
            ok, next_origin = linked, o[j]
        landed = ok & (arr[j] + ad[j] <= cut)
        left = ok & ~landed & (dep[j] + dd[j] <= cut)
        overdue = ok & ~landed & ~left & (dep[j] <= cut)
        known = np.where(landed, ad[j], np.where(left, dd[j], np.where(overdue, cut - dep[j], 0.)))
        ground = np.nan_to_num(next_dep - arr[j])
        values = (ok, landed, left, overdue, np.arcsinh(known / 15), (own - dep[j]) / 360,
                  np.clip(ground, -60, 600) / 120, np.nan_to_num(arr[j] - dep[j]) / 180)
        for k, v in enumerate(values):
            out[:, step - 1, k] = np.where(ok, v, 0)
        next_dep = dep[j]
    return out[order]


def hour_sequence(events, left, dd, query, cut, hours=4):
    """Departures from the airport in each of the last four hours, newest first."""
    ok = np.where(np.isfinite(left), dd, np.nan)
    store = Events(events, left, [ok, (dd >= 15).astype(float)])
    out = np.zeros((len(cut), hours, len(HOUR)), dtype=np.float16)
    for h in range(hours):
        n, (total, count) = store.window(query, cut - 60 * h, 60)
        out[:, h, 0] = np.arcsinh(np.nan_to_num(ratio(total, n)) / 15)
        out[:, h, 1] = np.nan_to_num(ratio(count, n))
        out[:, h, 2] = np.log1p(n) / 3
    return out


def build(raw, codes, sequences=False):
    """codes maps October's numeric airport identifiers to letters."""
    year = C("YEAR") if "YEAR" in raw.columns else pl.lit(2015)
    day = (pl.date(year, C("MONTH"), C("DAY")) - pl.date(2014, 12, 31)).dt.total_days().cast(pl.Int64)
    frame = raw.with_row_index("ROW").with_columns(
        day.alias("DOY"), (((day >= DST[0]) & (day < DST[1])) | ((day >= DST[2]) & (day < DST[3]))).alias("SUMMER"),
        C("ORIGIN_AIRPORT").replace(codes).alias("O"), C("DESTINATION_AIRPORT").replace(codes).alias("D"))
    shift = offsets(frame)
    airports = sorted(set(frame["O"].unique()) | set(frame["D"].unique()))
    number = {a: i for i, a in enumerate(airports)}
    zone = np.array([[shift.get((s, a), np.nan) for a in airports] for s in (False, True)])
    frame = frame.with_columns(C("O").replace_strict(number, return_dtype=pl.Int64).alias("OI"),
                               C("D").replace_strict(number, return_dtype=pl.Int64).alias("DI"),
                               C("AIRLINE").rank("dense").cast(pl.Int64).alias("A"),
                               C("TAIL_NUMBER").rank("dense").cast(pl.Int64).fill_null(-1).alias("TAIL"))
    local = frame.select(C("DOY") * 1440 + clock("SCHEDULED_DEPARTURE")).to_series().to_numpy()
    o, d, a = (frame[c].to_numpy() for c in ("OI", "DI", "A"))
    dep = local - 60 * zone[frame["SUMMER"].to_numpy().astype(int), o] + 1440
    print("flights without a time zone:", int(np.isnan(dep).sum()))
    duration = frame["SCHEDULED_TIME"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    dd, ad, taxi = (frame[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
                    for c in ("DEPARTURE_DELAY", "ARRIVAL_DELAY", "TAXI_OUT"))
    arr = dep + duration
    cut = np.nan_to_num(dep, nan=0).astype(np.int64) - CUTOFF
    frame = frame.select("ROW", "TAIL", "OI", "DI").with_columns(
        DEP=pl.Series(dep), ARR=pl.Series(arr), DEPARTURE_DELAY=pl.Series(dd), ARRIVAL_DELAY=pl.Series(ad))
    out, came_from = chain(frame, cut)
    legs = leg_sequence(frame, cut) if sequences else None
    del frame
    late = (dd >= 15).astype(float)
    left = np.where(np.isfinite(dd), dep + dd, np.nan)
    landed = arr + ad
    exits = np.where(np.isfinite(dd), np.maximum(np.minimum(left, dep + 180), dep), dep + 180)
    zero, one = np.zeros(len(dep), dtype=np.int64), np.ones(len(dep))
    pair = o * 100 + a
    for name, events, query, spans in (("ORIGIN", o, o, (60, 360)), ("DEST", o, d, (60, 180)),
                                       ("INBOUND_FROM", o, came_from, (180,)), ("SYSTEM", zero, zero, (60, 180)),
                                       ("AIRLINE_ALL", a, a, (60, 180))):
        store = Events(events, left, [dd, late])
        for span in spans:
            n, (total, count) = store.window(query, cut, span)
            bad = query < 0
            out[f"{name}_DEP_MEAN_{span}"] = np.where(bad, np.nan, ratio(total, n)).astype(np.float32)
            out[f"{name}_DEP_LATE_{span}"] = np.where(bad, np.nan, ratio(count, n)).astype(np.float32)
    for name, events, query in (("ORIGIN", d, o), ("DEST", d, d)):
        n, (total,) = Events(events, landed, [ad]).window(query, cut, 120)
        out[f"{name}_ARR_MEAN_120"] = ratio(total, n)
    n, (total,) = Events(o, left + taxi, [taxi]).window(o, cut, 90)
    out["ORIGIN_TAXI_OUT_90"] = ratio(total, n)
    for name, events, query in (("ORIGIN", o, o), ("DEST", o, d), ("SYSTEM", zero, zero), ("CARRIER_ORIGIN", pair, pair)):
        planned, gone = Events(events, dep, [one]), Events(events, exits, [one])
        stuck = planned.total(query, cut) - gone.total(query, cut)
        out[f"{name}_OVERDUE"] = stuck.astype(np.float32)
        out[f"{name}_OVERDUE_SHARE"] = ratio(stuck, planned.window(query, cut, 180)[0])
    missing = np.isnan(dep)
    out = {k: np.where(missing, np.nan, v).astype(np.float32) for k, v in out.items()}
    return (out, legs, hour_sequence(o, left, dd, o, cut)) if sequences else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    args = parser.parse_args()
    raw = pl.read_csv(args.raw, columns=RAW, schema_overrides={"ORIGIN_AIRPORT": pl.String, "DESTINATION_AIRPORT": pl.String})
    clean = pl.read_parquet(args.features, columns=["FLIGHT_ID", "ORIGIN_AIRPORT"])
    ids = clean["FLIGHT_ID"].to_numpy()
    pairs = pl.DataFrame({"RAW": raw["ORIGIN_AIRPORT"].gather(ids), "CLEAN": clean["ORIGIN_AIRPORT"]}).unique()
    codes = {r: c for r, c in pairs.iter_rows() if r != c}
    out, legs, hours = build(raw, codes, sequences=True)
    np.save(WORK / "legs.npy", legs[ids])
    np.save(WORK / "hours.npy", hours[ids])
    np.save(WORK / "live.npy", np.column_stack([v[ids] for v in out.values()]))
    (WORK / "live.txt").write_text("\n".join(out))
    print(len(out), "columns saved")


if __name__ == "__main__":
    main()
