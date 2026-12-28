"""What if every report arrived late? October-December 2016 with all live information 15 or 30 minutes older.

    python -m src.late_reports 15 [folder of monthly zips]

The data has no times at which departures, landings or weather reports were received. Here every live input is rebuilt as if nothing from
the last 15 (or 30) minutes before the cutoff had arrived yet. The frozen models are not trained again. Exploratory: the period was used before.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import average_precision_score

from src import broken_links, extra_features, live_features, shorthorizon, unseen_2016, weather_features
from src.richer import FOLDER
from src.richer_more import Quarter
from src.two_hour_compare import WORK, confusion

FINAL, YEAR = Path("data/unseen_final"), Path("data/two_hour_clean")


def small_year(folder):
    """A thousand 2015 flights, only because the builders always want 2015 next to a 2016 period."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = np.load(YEAR / "meta.npz")
    np.savez(folder / "meta.npz", **{k: meta[k][:1000] for k in ("id", "y", "suspect", "month", "day")})
    for f in ("legs", "tabular", "live", "hours", "tokens"):
        np.save(folder / f"{f}.npy", np.load(YEAR / f"{f}.npy", mmap_mode="r")[:1000])
    for f in ("schema.json", "live.txt"):
        (folder / f).write_text((YEAR / f).read_text())


def build(lag, bts):
    root = Path(f"data/late_{lag}")
    year, new = root / "2015", root / "flights"
    small_year(year)
    live_features.CUTOFF = 120 + lag
    recent, compare = shorthorizon.features, unseen_2016.check_overlap
    shorthorizon.features = lambda raw, hours: recent(raw, hours + lag / 60)
    # The flights must still be the same ones; their live inputs are meant to differ.
    unseen_2016.check_overlap = lambda a, b, la, lb, columns=None: {"not compared": 1.} if columns else compare(a, b, la, lb)
    if not (new / "meta.npz").exists():
        unseen_2016.build(SimpleNamespace(features="data/processed/features_v1.parquet", raw="data/raw/flights.csv", bts=bts), months=tuple(range(1, 13)), first=610, since=(2016, 8, 28), save=new, before=Path("data/unseen_last"), overlap=9)
    for module in (extra_features, weather_features):
        module.CLEAN, module.PERIODS = year, {new: (10, 12)}
    for module, *flags in ((extra_features,), (extra_features, "--legs"), (weather_features,)):
        sys.argv = ["build", "--bts", bts, "--last", "12", *flags]
        module.main()
    broken_links.SOURCES, broken_links.TARGET = {"2015": year, "flights": new}, root / "linked"
    report = Path("results/two_hour_linked/links.json")
    before = report.read_text()
    broken_links.prepare()
    report.write_text(before)
    out = root / "linked" / "flights"
    if not (out / "weather.npy").exists():
        (out / "weather.npy").hardlink_to(new / "weather.npy")
    return out


def main():
    lag, bts = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "data/raw/2016"
    folder = build(lag, bts)
    q, saved, cuts = Quarter(folder.resolve()), np.load(WORK / "richer_scores_2016_4.npz"), json.loads((FOLDER / "october_december_2016.json").read_text())["thresholds"]
    y = np.load(FINAL / "meta.npz")["y"]
    assert np.array_equal(np.load(folder.parents[1] / "flights" / "keys.npy"), np.load(FINAL / "keys.npy")) and np.array_equal(q.meta["y"], y)
    x, t = q.tree("new"), q.transformer("new")
    out = {}
    for name, s in (("new_xgboost", x), ("new_transformer", t), ("new_fusion", (x + t) / 2)):
        out[name] = dict(ap=float(average_precision_score(y, s)), ap_on_time_reports=float(average_precision_score(y, saved[name])), **confusion(y, s >= cuts[name]))
    path = FOLDER / "late_reports.json"
    path.write_text(json.dumps((json.loads(path.read_text()) if path.exists() else {}) | {str(lag): out}, indent=2))
    print(lag, {k: {m: round(100 * r[m], 2) for m in ("ap", "ap_on_time_reports", "f1", "precision", "recall")} for k, r in out.items()}, "LATE DONE", flush=True)


if __name__ == "__main__":
    main()
