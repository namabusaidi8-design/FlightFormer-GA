"""Airport weather as it was known two hours before departure.

    python -m src.weather_features    # needs data/weather/obs and data/weather/taf (Iowa State archive)

- Observations (METAR): the newest report at least 10 minutes old at the cutoff, for origin and destination.
- Forecasts (TAF): the newest forecast issued at least 5 minutes before the cutoff, read for the scheduled departure at the origin
  and the scheduled arrival at the destination.
The archive has observation and issue times but no reception times, so both delays are assumptions. Later weather is never used.
Airports without a file, and reports older than three hours, are left missing. No flight is dropped.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl

from src import live_features as live
from src.extra_features import CLEAN, PERIODS, load

C, WEATHER = pl.col, Path("data/weather")
OBS_LAG, TAF_LAG, STALE = 10, 5, 180
START = pl.datetime(2014, 12, 31)
KINDS = dict(THUNDER="TS", SNOW="SN|PL|GS|SG|IC", FREEZING="FZ", RAIN="RA|DZ|SH", FOG="FG|BR|HZ|FU")
OBS = ["AGE", "WIND", "GUST", "VISIBILITY", "CEILING", "TEMPERATURE", "SPREAD", "PRECIPITATION", "CATEGORY", *KINDS, "VISIBILITY_CHANGE", "WIND_CHANGE", "THUNDER_3H"]
TAF = ["ISSUED", "WIND", "GUST", "VISIBILITY", "CEILING", "CATEGORY", *KINDS, "WORST_CATEGORY", "WORST_THUNDER"]
COLUMNS = [f"WX_{side}_{c}" for side in ("ORIGIN", "DEST") for c in OBS] + [f"FX_{side}_{c}" for side in ("ORIGIN", "DEST") for c in TAF]


def category(visibility, ceiling):
    """0 clear, 1 marginal, 2 instrument, 3 low instrument (standard US limits)."""
    v, c = np.nan_to_num(visibility, nan=10), np.nan_to_num(ceiling, nan=20_000)
    return np.maximum((v <= 5).astype(float) + (v < 3) + (v < 1), (c <= 3000).astype(float) + (c < 1000) + (c < 500))


def minutes(name):
    return ((C(name).str.to_datetime("%Y-%m-%d %H:%M", strict=False) - START).dt.total_minutes()).cast(pl.Float64)


def observations(path):
    f = pl.read_csv(gzip.open(path).read(), infer_schema=False).with_columns(minutes("valid").alias("T"))
    f = f.filter(C("T").is_not_null()).unique("T", keep="last").sort("T")
    number = lambda c: f[c].cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
    ceiling = np.full(f.height, np.nan)
    for i in (3, 2, 1):  # lowest broken or overcast layer
        cover = f[f"skyc{i}"].fill_null("").is_in(["BKN", "OVC", "VV"]).to_numpy()
        ceiling = np.where(cover, number(f"skyl{i}"), ceiling)
    codes, wind, vis = f["wxcodes"].fill_null(""), number("sknt"), number("vsby")
    t = f["T"].to_numpy()
    out = dict(WIND=wind, GUST=np.fmax(number("gust"), wind), VISIBILITY=vis, CEILING=np.where(np.isnan(ceiling), 20_000, ceiling), TEMPERATURE=number("tmpf"), SPREAD=number("tmpf") - number("dwpf"), PRECIPITATION=number("p01i"), CATEGORY=category(vis, ceiling))
    out |= {k: codes.str.contains(v).to_numpy().astype(float) for k, v in KINDS.items()}
    before = np.maximum(np.searchsorted(t, t - 120, side="right") - 1, 0)  # two hours earlier
    out["VISIBILITY_CHANGE"], out["WIND_CHANGE"] = vis - vis[before], wind - wind[before]
    storms = np.concatenate([[0], np.cumsum(out["THUNDER"])])
    out["THUNDER_3H"] = (storms[1:] - storms[np.searchsorted(t, t - 180, side="left")] > 0).astype(float)
    return t, np.column_stack([out[c] for c in OBS[1:]])


def at_cutoff(report, cut):
    t, values = report
    i = np.searchsorted(t, cut - OBS_LAG, side="right") - 1
    age = np.where(i >= 0, cut - t[np.maximum(i, 0)], np.inf)
    out = np.column_stack([age, values[np.maximum(i, 0)]])
    out[age > STALE] = np.nan
    return out


def forecasts(path):
    f = pl.read_csv(gzip.open(path).read(), infer_schema=False).with_columns(minutes("valid").alias("T"), minutes("fx_valid").alias("FROM"), minutes("fx_valid_end").alias("TO"))
    f = f.filter(C("T").is_not_null() & C("FROM").is_not_null()).with_columns((C("is_tempo") == "True").alias("TEMPO")).sort("T", "TEMPO", "FROM", maintain_order=True)
    number = lambda c: f[c].cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
    # Lists such as ['SCT', 'BKN'] and [2500, 5000].
    cover, level = f["skyc"].fill_null("[]").to_list(), f["skyl"].fill_null("[]").to_list()
    ceiling = np.full(f.height, np.nan)
    for i, (a, b) in enumerate(zip(cover, level)):
        if "BKN" in a or "OVC" in a or "VV" in a:
            a, b = a.strip("[]").replace("'", "").split(", "), b.strip("[]").split(", ")
            heights = [float(h) for s, h in zip(a, b) if s in ("BKN", "OVC", "VV") and h not in ("None", "")]
            ceiling[i] = min(heights) if heights else np.nan
    wind, vis, codes = number("sknt"), number("visibility"), f["presentwx"].fill_null("")
    out = dict(WIND=wind, GUST=np.fmax(number("gust"), wind), VISIBILITY=vis, CEILING=np.where(np.isnan(ceiling), 20_000, ceiling), CATEGORY=category(vis, ceiling)) | {k: codes.str.contains(v).to_numpy().astype(float) for k, v in KINDS.items()}
    return dict(t=f["T"].to_numpy(), start=f["FROM"].to_numpy(), end=f["TO"].fill_null(np.nan).to_numpy(), tempo=f["TEMPO"].to_numpy(), values=np.column_stack([out[c] for c in TAF[1:11]]))


def forecast_for(taf, cut, when):
    """Newest forecast at the cutoff, read for time `when`; temporary worse conditions are kept apart."""
    issued = np.unique(taf["t"])
    i = np.searchsorted(issued, cut - TAF_LAG, side="right") - 1
    age = np.where(i >= 0, cut - issued[np.maximum(i, 0)], np.inf)
    group = np.searchsorted(issued, taf["t"])
    out, big = np.full((len(cut), len(TAF)), np.nan), 10_000_000.
    main = np.flatnonzero(~taf["tempo"])
    key = group[main] * big + taf["start"][main]  # sorted, because rows are sorted by issue then start
    j = np.searchsorted(key, np.maximum(i, 0) * big + when, side="right") - 1
    ok = (age <= 720) & (j >= 0) & (group[main][np.maximum(j, 0)] == i)
    row = main[np.maximum(j, 0)]
    out[ok, 0], out[ok, 1:11] = age[ok], taf["values"][row[ok]]
    worst, storm = out[:, 5].copy(), out[:, 6].copy()
    tempo = np.flatnonzero(taf["tempo"])
    if len(tempo):
        first = np.searchsorted(group[tempo], np.maximum(i, 0), side="left")
        for k in range(6):
            q = np.minimum(first + k, len(tempo) - 1)
            r = tempo[q]
            hit = ok & (first + k < len(tempo)) & (group[r] == i) & (taf["start"][r] <= when) & (np.nan_to_num(taf["end"][r], nan=-1) >= when)
            worst, storm = np.where(hit, np.fmax(worst, taf["values"][r, 4]), worst), np.where(hit, np.fmax(storm, taf["values"][r, 5]), storm)
    out[:, 11], out[:, 12] = worst, storm
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--bts", default="data/raw/2016")
    parser.add_argument("--last", type=int, default=9)
    args = parser.parse_args()
    f, size, airports = load(args, tuple(range(1, args.last + 1)))
    # The shared clock is Atlanta's local time; move it to UTC, in minutes since 31 December 2014.
    D, day = live.DST, f["DOY"]
    summer = ((day >= D[0]) & (day < D[1])) | ((day >= D[2]) & (day < D[3]))
    shift = np.where(summer, 240, 300) - 1440
    cut, dep, arr = (f[k] + shift for k in ("cut", "dep", "arr"))
    side = dict(ORIGIN=f["OI"], DEST=f["DI"])
    meta, jobs = np.load(CLEAN / "meta.npz"), []
    jobs.append((CLEAN, meta["id"].astype(np.int64), meta["y"]))
    for folder, (a, b) in PERIODS.items():
        if (folder / "meta.npz").exists():
            jobs.append((folder, np.flatnonzero(f["used"] & (f["YEAR"] == 2016) & (f["MONTH"] >= a) & (f["MONTH"] <= b)), np.load(folder / "meta.npz")["y"]))
    dd = f["dd"]
    del f
    obs = {i: observations(p) for i, a in enumerate(airports) if (p := WEATHER / "obs" / f"{a}.csv.gz").exists()}
    taf = {i: forecasts(p) for i, a in enumerate(airports) if (p := WEATHER / "taf" / f"{a}.csv.gz").exists()}
    print(len(obs), "airports with observations,", len(taf), "with forecasts", flush=True)
    for folder, rows, y in jobs:
        assert np.array_equal(dd[rows] >= 15, y == 1), folder
        out = np.full((len(rows), len(COLUMNS)), np.nan, dtype=np.float32)
        for s, name in enumerate(("ORIGIN", "DEST")):
            place, when = side[name][rows], (dep if name == "ORIGIN" else np.where(np.isnan(arr), dep + 120, arr))[rows]
            for i in np.unique(place):
                k = np.flatnonzero(place == i)
                if i in obs:
                    out[k, s * len(OBS):(s + 1) * len(OBS)] = at_cutoff(obs[i], cut[rows][k])
                if i in taf:
                    a = 2 * len(OBS) + s * len(TAF)
                    out[k, a:a + len(TAF)] = forecast_for(taf[i], cut[rows][k], when[k])
        np.save(folder / "weather.npy", out)
        cover = {c: round(float(np.isfinite(out[:, COLUMNS.index(c)]).mean()), 3) for c in ("WX_ORIGIN_WIND", "WX_DEST_WIND", "FX_ORIGIN_WIND", "FX_DEST_WIND")}
        print(folder, out.shape, "coverage", cover, flush=True)
    (CLEAN / "weather.json").write_text(json.dumps(COLUMNS))


if __name__ == "__main__":
    main()
