"""Hide aircraft inputs when the recorded aircraft's earlier flights do not connect.

An airline plans an aircraft's flights so that each one starts where the last one ended. If the recorded aircraft's previous flight was
scheduled to end at another airport, or to overlap this one, the aircraft was swapped in later. The time test in src.clean_aircraft misses
the airport case. The same holds between earlier flights that had not left by the cutoff.

    python -m src.broken_links effect     # what this did to the published scores
    python -m src.broken_links prepare    # writes corrected inputs to data/linked/<period>
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from src.clean_aircraft import AIRCRAFT

SOURCES = {"2015": Path("data/two_hour_clean"), "2016_1": Path("data/unseen"), "2016_2": Path("data/unseen_later"), "2016_3": Path("data/unseen_last"), "2016_4": Path("data/unseen_final")}
TARGET = Path("data/linked")


def broken(before, connected):
    """before: sequence without the airport check. connected: the same, cut at the first break. True where the break was not yet visible at the cutoff."""
    here, kept = np.asarray(before[:, :, 0]) > 0, np.asarray(connected[:, :, 0]) > 0
    moved = (np.asarray(before[:, :, 1]) > 0) | (np.asarray(before[:, :, 2]) > 0)
    bad = here[:, 0] & ~kept[:, 0]
    for i in range(1, here.shape[1]):
        bad |= here[:, i] & ~kept[:, i] & kept[:, i - 1] & ~moved[:, i - 1]
    return bad


def masks(folder):
    meta = np.load(folder / "meta.npz")
    return meta, broken(np.load(folder / "legs.npy", mmap_mode="r"), np.load(folder / "legs_linked.npy", mmap_mode="r")) & ~meta["suspect"]


def prepare():
    columns = json.loads((SOURCES["2015"] / "schema.json").read_text())["columns"]
    live, extra = (SOURCES["2015"] / "live.txt").read_text().split("\n"), json.loads((SOURCES["2015"] / "extra.json").read_text())
    report = {}
    for name, folder in SOURCES.items():
        if not (folder / "legs_linked.npy").exists() or (TARGET / name / "meta.npz").exists():
            continue
        out = TARGET / name
        out.mkdir(parents=True, exist_ok=True)
        meta, new = masks(folder)
        bad = meta["suspect"] | new
        for part, labels in (("tabular", columns), ("live", live), ("extra", extra)):
            shutil.copy(folder / f"{part}.npy", out)
            a = np.load(out / f"{part}.npy", mmap_mode="r+")
            for i, label in enumerate(labels):
                if label.startswith((*AIRCRAFT, "AIRCRAFT_")):
                    column = np.asarray(a[:, i]).copy()
                    column[bad] = np.nan
                    a[:, i] = column
            a.flush()
        legs = np.load(folder / "legs_linked.npy")
        legs[bad] = 0
        np.save(out / "legs.npy", legs)
        for f in ("hours.npy", "tokens.npy", "schema.json", "live.txt", "extra.json", "ff2.npy"):
            if (folder / f).exists() and not (out / f).exists():
                os.link(folder / f, out / f)
        np.savez(out / "meta.npz", **{k: meta[k] for k in meta if k != "suspect"}, suspect=bad)
        report[name] = dict(time_test=float(meta["suspect"].mean()), airport_test=float(new.mean()), delayed_airport_test=float(meta["y"][new].mean()), delayed_other=float(meta["y"][~bad].mean()))
        print(name, report[name], flush=True)
    path = Path("results/two_hour_linked/links.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | report, indent=2))


def effect():
    """Published models, with and without the flights the airport test finds."""
    from src.selective_fusion import later_scores
    from src.two_hour_compare import WORK
    x, t, later = dict(np.load(WORK / "scores_model_xgboost_sequence_42.npz")), dict(np.load(WORK / "scores_tf_main_42.npz")), later_scores()
    plain, last = dict(np.load(WORK / "scores_model_xgboost_42.npz")), np.load(WORK / "scores_july_september.npz")
    rows = {}
    for name, period, fusion, tree in (("Nov-Dec 2015", "2015", (x["november_december"] + t["november_december"]) / 2, plain["november_december"]), ("Jan-Mar 2016", "2016_1", (x["unseen_2016"] + t["unseen_2016"]) / 2, plain["unseen_2016"]),
                                       ("Apr-Jun 2016", "2016_2", (later["x"] + later["t"]) / 2, None), ("Jul-Sep 2016", "2016_3", last["fusion"], last["xgboost"])):
        meta, new = masks(SOURCES[period])
        k = meta["month"] >= 11 if period == "2015" else np.ones(len(meta["y"]), dtype=bool)
        y, new, s = meta["y"][k], new[k], meta["suspect"][k]
        ap = lambda v, q: None if v is None else round(100 * float(average_precision_score(y[q], v[q])), 2)
        rows[name] = dict(share=round(100 * float(new.mean()), 2), delayed=round(100 * float(y[new].mean()), 1), fusion=ap(fusion, ~s | s), fusion_without=ap(fusion, ~new), xgboost=ap(tree, ~s | s), xgboost_without=ap(tree, ~new))
        print(name, rows[name], flush=True)
    Path("results/two_hour_linked").mkdir(parents=True, exist_ok=True)
    Path("results/two_hour_linked/effect.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    dict(prepare=prepare, effect=effect)[sys.argv[1]]()
