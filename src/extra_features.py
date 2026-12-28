"""New two-hour inputs: when the incoming aircraft will really be ready, airport load, and steadier delay history.

    python -m src.extra_features    # needs the 2016 monthly files; writes extra.npy beside every period's inputs

One pass covers 2015 and 2016 with the same code. Three rules keep it honest:
- live inputs use events at or before the cutoff (two hours before departure);
- normal turnaround times, flight times and airport capacity come from earlier calendar months only;
- delay history uses flights from at least two days before.
Columns starting with AIRCRAFT_ depend on the recorded aircraft and are hidden for suspect flights.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from src import live_features as live
from src.live_features import Events, clock, ratio
from src.unseen_2016 import read_bts

C = pl.col
CLEAN = Path("data/two_hour_clean")
PERIODS = {Path("data/unseen"): (1, 3), Path("data/unseen_later"): (4, 6), Path("data/unseen_last"): (7, 9), Path("data/unseen_final"): (10, 12)}
LEGS, FALLBACK_TURN, FALLBACK_WAIT = 4, 35., 15.


def load(args, months):
    """All flights of 2015 and 2016 as plain arrays on one UTC clock."""
    types = {"ORIGIN_AIRPORT": pl.String, "DESTINATION_AIRPORT": pl.String}
    old = pl.read_csv(args.raw, columns=[*live.RAW, "CANCELLED"], schema_overrides=types)
    clean = pl.read_parquet(args.features, columns=["FLIGHT_ID", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"])
    codes = {}
    for side in types:
        pairs = pl.DataFrame({"RAW": old[side].gather(clean["FLIGHT_ID"]), "CLEAN": clean[side]}).unique()
        codes.update({r: c for r, c in pairs.iter_rows() if r != c})
    keep = ["YEAR", *live.RAW, "CANCELLED"]
    tidy = lambda f: f.select(keep).with_columns(C("YEAR", "MONTH", "DAY", "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL", "CANCELLED").cast(pl.Int32),
                                                 C("SCHEDULED_TIME", "DEPARTURE_DELAY", "ARRIVAL_DELAY", "TAXI_OUT").cast(pl.Float32))
    raw = tidy(old.with_columns(pl.lit(2015).alias("YEAR"), C(*types).replace(codes)))
    size = raw.height
    del old, clean
    if months:
        raw = pl.concat([raw, tidy(read_bts(args.bts, months))])
    day = (pl.date("YEAR", "MONTH", "DAY") - pl.date(2014, 12, 31)).dt.total_days().cast(pl.Int32)
    D = live.DST
    raw = raw.with_columns(day.alias("DOY"), (((day >= D[0]) & (day < D[1])) | ((day >= D[2]) & (day < D[3]))).alias("SUMMER"), C("ORIGIN_AIRPORT").alias("O"), C("DESTINATION_AIRPORT").alias("D"))
    shift = live.offsets(raw)
    airports = sorted(set(raw["O"].unique()) | set(raw["D"].unique()))
    number = {a: i for i, a in enumerate(airports)}
    zone = np.array([[shift.get((s, a), np.nan) for a in airports] for s in (False, True)])
    raw = raw.with_columns(C("O").replace_strict(number, return_dtype=pl.Int32).alias("OI"), C("D").replace_strict(number, return_dtype=pl.Int32).alias("DI"),
                           (C("AIRLINE").rank("dense") - 1).cast(pl.Int32).alias("A"), C("TAIL_NUMBER").rank("dense").cast(pl.Int32).fill_null(-1).alias("TAIL"))
    get = lambda e: raw.select(e).to_series().to_numpy()
    f = {k: get(C(k)) for k in ("OI", "DI", "A", "TAIL", "DOY", "MONTH", "YEAR")}
    f["dep"] = get(C("DOY") * 1440 + clock("SCHEDULED_DEPARTURE")) - 60 * zone[get(C("SUMMER").cast(pl.Int8)), f["OI"]] + 1440
    for k, c in (("span", "SCHEDULED_TIME"), ("dd", "DEPARTURE_DELAY"), ("ad", "ARRIVAL_DELAY")):
        f[k] = get(C(c).fill_null(np.nan)).astype(np.float64)
    f["arr"], f["cut"] = f["dep"] + f["span"], np.nan_to_num(f["dep"]).astype(np.int64) - live.CUTOFF
    f["hour"], f["used"] = get(clock("SCHEDULED_DEPARTURE") // 60 % 24).astype(np.int32), get((C("CANCELLED") == 0) & C("DEPARTURE_DELAY").is_not_null())
    f["period"] = (f["YEAR"] - 2015) * 12 + f["MONTH"] - 1  # 0 is January 2015
    return f, size, airports


# ---- what earlier months say about normal operations ------------------------------------------
def shrunk(values, n, parent, strength):
    return (np.nan_to_num(values) * n + parent * strength) / (n + strength)


def predecessors(f, rows):
    """Order rows by aircraft and time. Returns the order and, for each, whether the row before it is a valid incoming flight."""
    order = rows[np.lexsort((rows, f["dep"][rows], f["TAIL"][rows]))]
    ok = np.zeros(len(order), dtype=bool)
    a, b = order[:-1], order[1:]
    ground = f["dep"][b] - f["arr"][a]
    ok[1:] = (f["TAIL"][a] == f["TAIL"][b]) & (f["TAIL"][b] >= 0) & (f["DI"][a] == f["OI"][b]) & (ground >= 0) & (ground <= 720)
    return order, ok


def norms(f, period, airports):
    """Normal turnaround, flight time and capacity from the six months before `period`."""
    rows = np.flatnonzero((f["period"] < period) & (f["period"] >= period - 6) & f["used"])
    airlines, places = int(f["A"].max()) + 1, len(airports)
    if not len(rows):
        return dict(turn=np.full((airlines, places), FALLBACK_TURN), middle=np.full((airlines, places), np.nan), support=np.zeros((airlines, places)), air=None, waits=None, capacity=np.full((2, places), np.nan))
    order, ok = predecessors(f, rows)
    b, a = order[1:][ok[1:]], order[:-1][ok[1:]]
    turn = f["dep"][b] + f["dd"][b] - f["arr"][a] - f["ad"][a]
    # Turns that were under time pressure show how fast the aircraft can be turned.
    tight = np.isfinite(turn) & (turn >= 15) & (turn <= 240) & (f["dep"][b] - f["arr"][a] - f["ad"][a] < 60)
    t = pl.DataFrame(dict(A=f["A"][b][tight], O=f["OI"][b][tight], T=turn[tight]))
    stats = lambda keys: t.group_by(keys).agg(C("T").quantile(.2).alias("LOW"), C("T").median().alias("MID"), pl.len().alias("N"))
    whole, air = t["T"].quantile(.2), stats(["A"])
    low_a, mid_a = np.full(airlines, whole), np.full(airlines, t["T"].median())
    low_a[air["A"].to_numpy()] = shrunk(air["LOW"].to_numpy(), air["N"].to_numpy(), whole, 200)
    mid_a[air["A"].to_numpy()] = air["MID"].to_numpy()
    low, mid, n = np.repeat(low_a[:, None], places, 1), np.repeat(mid_a[:, None], places, 1), np.zeros((airlines, places))
    g = stats(["A", "O"])
    i, j, k = g["A"].to_numpy(), g["O"].to_numpy(), g["N"].to_numpy()
    low[i, j], mid[i, j], n[i, j] = shrunk(g["LOW"].to_numpy(), k, low_a[i], 50), shrunk(g["MID"].to_numpy(), k, mid_a[i], 50), k
    # Minutes a flight gains or loses in the air compared with its timetable.
    gain = f["ad"][rows] - f["dd"][rows]
    fine = np.isfinite(gain)
    key = (f["A"][rows].astype(np.int64) * places + f["OI"][rows]) * places + f["DI"][rows]
    g = pl.DataFrame(dict(K=key[fine], G=gain[fine])).group_by("K").agg(C("G").median(), pl.len().alias("N")).sort("K")
    overall = float(np.median(gain[fine]))
    waits = np.sort(f["dd"][rows][np.isfinite(f["dd"][rows])])
    capacity = np.full((2, places), np.nan)
    for side, (group, time) in enumerate(((f["OI"], f["dep"] + f["dd"]), (f["DI"], f["arr"] + f["ad"]))):
        moved = np.isfinite(time[rows])
        h = pl.DataFrame(dict(P=group[rows][moved], H=(time[rows][moved] // 60).astype(np.int64))).group_by("P", "H").len().group_by("P").agg(C("len").quantile(.95))
        capacity[side, h["P"].to_numpy()] = h["len"].to_numpy()
    return dict(turn=low, middle=mid, support=n, air=(g["K"].to_numpy(), shrunk(g["G"].to_numpy(), g["N"].to_numpy(), overall, 20), overall), waits=waits, capacity=capacity)


def flight_time(f, norm, i, places):
    """Expected gate-to-gate minutes."""
    if norm["air"] is None:
        return f["span"][i]
    key = (f["A"][i].astype(np.int64) * places + f["OI"][i]) * places + f["DI"][i]
    known, gain, overall = norm["air"]
    at = np.minimum(np.searchsorted(known, key), len(known) - 1)
    return f["span"][i] + np.where(known[at] == key, gain[at], overall)


def total_wait(norm, waited):
    """Median final delay of flights that were already `waited` minutes late."""
    if norm["waits"] is None:
        return waited + FALLBACK_WAIT
    w, n = norm["waits"], len(norm["waits"])
    first = np.searchsorted(w, waited, side="right")
    return np.maximum(w[np.minimum((first + n) // 2, n - 1)], waited + 1)


# ---- inputs -----------------------------------------------------------------------------------
def aircraft(f, rows, norm, places):
    """Follow the aircraft's flights forward from what is known at the cutoff to its expected ready time."""
    order, linked = predecessors(f, rows)
    n, here = len(order), np.arange(len(order))
    cut, chain, ok = f["cut"][order], [], np.ones(n, dtype=bool)
    for step in range(1, LEGS + 1):
        ok = ok & (here - step + 1 >= 0) & linked[np.maximum(here - step + 1, 0)]
        chain.append((order[np.maximum(here - step, 0)], ok))
    ready_from = np.full(n, np.nan)  # expected arrival of the leg one step earlier
    status, chained = np.zeros(n), np.zeros(n)
    for j, ok in chain[::-1]:
        dep, arr, dd, ad = f["dep"][j], f["arr"][j], f["dd"][j], f["ad"][j]
        length = flight_time(f, norm, j, places)
        landed = ok & (arr + ad <= cut)
        left = ok & ~landed & (dep + dd <= cut)
        overdue = ok & ~landed & ~left & (dep <= cut)
        turn = norm["turn"][f["A"][j], f["OI"][j]]
        leaves = np.fmax(dep, ready_from + turn)
        leaves = np.where(overdue, np.fmax(leaves, dep + total_wait(norm, cut - dep)), leaves)
        arrives = np.where(landed, arr + ad, np.where(left, np.maximum(dep + dd + length, cut + 1), np.fmax(leaves + length, cut + 1)))
        ready_from = np.where(ok, arrives, ready_from)
        status = np.where(ok, 1 + left + 2 * overdue + 3 * (~landed & ~left & ~overdue), 0)
        chained += ok
    first, has = chain[0]
    turn, middle = norm["turn"][f["A"][order], f["OI"][order]], norm["middle"][f["A"][order], f["OI"][order]]
    ready_from = np.where(has, ready_from, np.nan)
    ground = np.where(has, f["dep"][order] - f["arr"][first], np.nan)
    late = ready_from + turn - f["dep"][order]
    out = dict(AIRCRAFT_READY_LATE=late, AIRCRAFT_READY_LATE_MEDIAN=ready_from + middle - f["dep"][order], AIRCRAFT_ARRIVAL_LATE=ready_from - np.where(has, f["arr"][first], np.nan), AIRCRAFT_ARRIVES_AFTER_CUTOFF=ready_from - cut,
               AIRCRAFT_BUFFER=ground - turn, AIRCRAFT_STATUS=np.where(has, status, 0), AIRCRAFT_LEGS_LINKED=chained)
    back = np.empty(n, dtype=np.int64)
    back[np.searchsorted(rows, order)] = here
    out = {k: v[back] for k, v in out.items()}
    own = (f["A"][rows], f["OI"][rows])
    return out | dict(TURN_NORMAL=norm["turn"][own], TURN_MEDIAN=norm["middle"][own], TURN_SUPPORT=np.log1p(norm["support"][own]))


def load_inputs(f, rows, norm, places):
    """How busy the airports will be, compared with what they can normally handle, and how delays are moving."""
    o, d, a, cut, dep, arr, dd = (f[k][rows] for k in ("OI", "DI", "A", "cut", "dep", "arr", "dd"))
    o, d, a = o.astype(np.int64), d.astype(np.int64), a.astype(np.int64)
    one, left = np.ones(len(rows)), np.where(np.isfinite(dd), dep + dd, np.nan)
    leaving, landing = Events(o, dep, [one]), Events(d, arr, [one])
    between = lambda store, q, lo, hi: (store.total(q, hi) - store.total(q, lo)).astype(np.float64)
    top = np.fmax(norm["capacity"], 1)
    out = {}
    for name, q in (("ORIGIN", o), ("DEST", d)):
        for side, store in (("DEPARTURES", leaving), ("ARRIVALS", landing)):
            cap = top[int(side == "ARRIVALS"), q]
            out[f"LOAD_{name}_{side}_NEXT_60"] = between(store, q, cut, cut + 60) / cap
            out[f"LOAD_{name}_{side}_AT_DEPARTURE"] = between(store, q, cut + 90, cut + 150) / cap
        gone = Events(o, np.where(np.isfinite(dd), np.clip(left, dep, dep + 180), dep + 180), [one])
        out[f"LOAD_{name}_BACKLOG"] = (leaving.total(q, cut) - gone.total(q, cut)) / top[0, q]
    out["LOAD_ORIGIN_CAPACITY"] = norm["capacity"][0, o]
    late = (dd >= 15).astype(np.float64)
    airport, pair, route = Events(o, left, [dd, late]), Events(o * 100 + a, left, [dd, late]), Events(o * places + d, left, [dd, late])
    n1, (m1, _) = airport.window(o, cut, 30)
    n2, (m2, _) = airport.window(o, cut - 30, 60)
    out["TREND_ORIGIN_MEAN_30"] = ratio(m1, n1)
    out["TREND_ORIGIN_CHANGE"] = ratio(m1, n1) - ratio(m2, n2)
    n, (m, l) = pair.window(o * 100 + a, cut, 180)
    out["LIVE_CARRIER_ORIGIN_MEAN_180"], out["LIVE_CARRIER_ORIGIN_LATE_180"], out["LIVE_CARRIER_ORIGIN_COUNT_180"] = ratio(m, n), ratio(l, n), n
    n, (m, l) = route.window(o * places + d, cut, 360)
    out["LIVE_ROUTE_MEAN_360"], out["LIVE_ROUTE_COUNT_360"] = ratio(m, n), n
    out["LOAD_CARRIER_NEXT_120"] = between(Events(o * 100 + a, dep, [one]), o * 100 + a, cut, cut + 120)
    return out


HISTORY = [f"HIST_{k}_{v}" for k in ("CARRIER_ORIGIN", "ORIGIN_HOUR", "CARRIER_HOUR", "ROUTE_PART", "CARRIER_DEST") for v in ("28", "120", "MINUTES_28", "COUNT_28")]


def history(f, places, wanted):
    """Shares of late flights over 28 and 120 days, pulled towards the overall share when there are few flights."""
    days, rows = int(f["DOY"].max()) + 1, np.flatnonzero(f["used"])
    part = np.digitize(f["hour"], (6, 12, 18))
    a, o, d = (f[k].astype(np.int64) for k in ("A", "OI", "DI"))
    keys = dict(CARRIER_ORIGIN=a * places + o, ORIGIN_HOUR=o * 24 + f["hour"], CARRIER_HOUR=a * 24 + f["hour"], ROUTE_PART=(o * places + d) * 4 + part, CARRIER_DEST=a * places + d)
    late, minutes = (f["dd"] >= 15), np.clip(np.nan_to_num(f["dd"]), -15, 180)
    end = np.maximum(f["DOY"][wanted] - 1, 0)  # counts up to and including two days before
    sums = lambda g, size, w: np.cumsum(np.concatenate([np.zeros((size, 1), np.float32), np.bincount(g[rows] * days + f["DOY"][rows], weights=w, minlength=size * days).reshape(size, days).astype(np.float32)], axis=1), axis=1, dtype=np.float32)
    base = [sums(np.zeros(len(a), np.int64), 1, w)[0] for w in (None, late[rows].astype(float))]
    for name, key in keys.items():
        _, g = np.unique(key, return_inverse=True)
        size = int(g.max()) + 1
        n, l, m = (sums(g, size, w) for w in (None, late[rows].astype(float), minutes[rows]))
        q = g[wanted]
        for span in (28, 120):
            start = np.maximum(end - span, 0)
            count, whole = n[q, end] - n[q, start], np.maximum(base[0][end] - base[0][start], 1)
            parent = (base[1][end] - base[1][start]) / whole
            yield f"HIST_{name}_{span}", np.where(whole > 1, (l[q, end] - l[q, start] + 30 * parent) / (count + 30), np.nan)
        yield f"HIST_{name}_MINUTES_28", ratio(m[q, end] - m[q, np.maximum(end - 28, 0)], n[q, end] - n[q, np.maximum(end - 28, 0)])
        yield f"HIST_{name}_COUNT_28", np.log1p(n[q, end] - n[q, np.maximum(end - 28, 0)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--bts", default="data/raw/2016")
    parser.add_argument("--last", type=int, default=9, help="last month of 2016 to build")
    parser.add_argument("--legs", action="store_true", help="only rebuild the aircraft sequences with connected flights")
    args = parser.parse_args()
    f, size, airports = load(args, tuple(range(1, args.last + 1)))
    places, columns = len(airports), None
    meta = np.load(CLEAN / "meta.npz")
    jobs = [(CLEAN, meta["id"].astype(np.int64), meta["y"], meta["suspect"])]
    for folder, (a, b) in PERIODS.items():
        if (folder / "meta.npz").exists():
            m = np.load(folder / "meta.npz")
            jobs.append((folder, np.flatnonzero(f["used"] & (f["YEAR"] == 2016) & (f["MONTH"] >= a) & (f["MONTH"] <= b)), m["y"], m["suspect"]))
    for folder, rows, y, _ in jobs:  # the same flights in the same order as the existing inputs
        assert len(rows) == len(y) and np.array_equal(f["dd"][rows] >= 15, y == 1), folder
    if args.legs:
        frame = pl.DataFrame(dict(ROW=np.arange(len(f["dep"])), TAIL=f["TAIL"], DEP=f["dep"], ARR=f["arr"], DEPARTURE_DELAY=f["dd"], ARRIVAL_DELAY=f["ad"], OI=f["OI"], DI=f["DI"]))
        cut = f["cut"]
        del f
        legs = live.leg_sequence(frame, cut, connected=True)
        for folder, rows, _, suspect in jobs:
            part = legs[rows]
            part[suspect] = 0
            before = np.load(folder / "legs.npy", mmap_mode="r")
            print(folder, "earlier flights kept", round(float(part[:, :, 0].sum() / np.asarray(before[:, :, 0], dtype=np.float32).sum()), 4), "flights changed", round(float((part[:, :, 0] != before[:, :, 0]).any(axis=1).mean()), 4), flush=True)
            np.save(folder / "legs_linked.npy", part)
        return
    wanted = np.concatenate([r for _, r, _, _ in jobs])
    place = np.full(len(f["dep"]), -1, dtype=np.int64)
    place[wanted] = np.arange(len(wanted))
    result = None
    for period in range(int(f["period"].max()) + 1):
        inside = f["period"] == period
        first = f["dep"][inside & np.isfinite(f["dep"])].min()
        rows = np.flatnonzero((inside | ((f["period"] == period - 1) & (f["dep"] >= first - 3 * 1440)) | ((f["period"] == period + 1) & (f["dep"] <= f["dep"][inside & np.isfinite(f["dep"])].max() + 360))) & np.isfinite(f["dep"]))
        norm = norms(f, period, airports)
        out = aircraft(f, rows, norm, places) | load_inputs(f, rows, norm, places)
        if result is None:
            live_names = list(out)
            columns = live_names + HISTORY
            result = np.lib.format.open_memmap(CLEAN / "extra_all.npy", mode="w+", dtype=np.float32, shape=(len(wanted), len(columns)))
            result[:] = np.nan
        take = inside[rows] & (place[rows] >= 0)
        for i, name in enumerate(live_names):
            result[place[rows[take]], i] = out[name][take]
        print("month", period, len(rows), "normal turnaround", round(float(np.median(out["TURN_NORMAL"][take])), 1), flush=True)
    result.flush()
    for k in ("dep", "arr", "cut", "ad", "span", "TAIL", "period"):
        del f[k]
    for name, v in history(f, places, wanted):
        result[:, columns.index(name)] = v
    hidden = [i for i, c in enumerate(columns) if c.startswith("AIRCRAFT_")]
    start = 0
    for folder, rows, _, suspect in jobs:
        part = np.array(result[start:start + len(rows)])
        start += len(rows)
        part[np.ix_(suspect, hidden)] = np.nan
        np.save(folder / "extra.npy", part)
        print(folder, part.shape, "missing", {c: round(float(np.isnan(part[:, i]).mean()), 3) for i, c in enumerate(columns) if np.isnan(part[:, i]).mean() > .02}, flush=True)
    (CLEAN / "extra_all.npy").unlink()
    (CLEAN / "extra.json").write_text(json.dumps(columns))
    print(len(columns), "columns")


if __name__ == "__main__":
    main()
