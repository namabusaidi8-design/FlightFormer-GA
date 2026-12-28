"""Alerts sent in real time: every flight is decided at its own cutoff, without seeing later flights.

    python -m src.alerts times [folder]    # stores every flight's cutoff time
    python -m src.alerts run               # current models, April-September 2016
    python -m src.alerts richer            # models with the new inputs, October-December 2016

Each day has an allowance: a fixed share of that day's scheduled flights, known in advance. October 2015 fixes how the allowance is
spread over the day and which score is needed in each hour. During the day the needed score moves only with the alerts already sent.
"""
import json
import sys

import numpy as np

from src.evidence import found_in_top, rates_of
from src.two_hour_compare import OUT, WORK

HOURS, FIRST, BUDGETS = 34, 3, (.05, .1, .2)


def slot(day, cut):
    """Hour of the cutoff within the flight's scheduled day, on the shared clock."""
    return np.clip((cut - (day + 1) * 1440) // 60 + FIRST, 0, HOURS - 1).astype(int)


class Policy:
    """Fitted on development scores: expected alerts and score distribution per hour."""

    def __init__(self, score, day, cut, share):
        hour, chosen = slot(day, cut), np.zeros(len(score), dtype=bool)
        for d in np.unique(day):  # what hindsight would have picked
            k = np.flatnonzero(day == d)
            chosen[k[np.argsort(-score[k], kind="stable")[:int(round(share * len(k)))]]] = True
        self.share, everyone = share, np.sort(score)
        self.spread = np.bincount(hour[chosen], minlength=HOURS) / max(chosen.sum(), 1)
        self.rate = np.array([chosen[hour == h].mean() if (hour == h).sum() >= 100 else share for h in range(HOURS)])
        self.scores = [np.sort(score[hour == h]) if (hour == h).sum() >= 100 else everyone for h in range(HOURS)]

    def needed(self, h, pace):
        """Score needed in hour h when alerts should be sent at `pace` times the usual rate."""
        s, rate = self.scores[h], min(self.rate[h] * pace, 1.)
        return np.inf if rate <= 0 else s[min(int((1 - rate) * len(s)), len(s) - 1)]

    def run(self, score, day, cut):
        """Alert flags, and the allowance of every day."""
        hour, flag, allowed = slot(day, cut), np.zeros(len(score), dtype=bool), {}
        order = np.lexsort((np.arange(len(score)), cut, day))
        left = np.concatenate([np.cumsum(self.spread[::-1])[::-1], [0]])  # share of the day's alerts usually still to come
        for k in np.split(order, np.flatnonzero(np.diff(day[order])) + 1):
            total = used = int(round(self.share * len(k)))
            allowed[int(day[k[0]])] = total
            for h in np.unique(hour[k]):
                due = k[hour[k] == h]  # already in cutoff order
                pace = used / (total * left[h]) if total and left[h] > 0 else 1.
                hit = due[score[due] >= self.needed(h, pace)][:max(used, 0)]
                flag[hit] = True
                used -= len(hit)
        return flag, allowed


def compare(dev, day_dev, cut_dev, new, y, day, cut):
    out = {}
    for share in BUDGETS:
        rows = {}
        for name, s in new.items():
            flag, allowed = Policy(dev[name], day_dev, cut_dev, share).run(s, day, cut)
            total = sum(allowed.values())
            rows[name] = dict(real_time=rates_of(int(y[flag].sum()), int(flag.sum()), int(y.sum())) | dict(allowance=total, unused=total - int(flag.sum())), hindsight=found_in_top(y, day, s, share))
            assert flag.sum() <= total
        out[str(int(1000 * share))] = rows
        print(share, {k: (v["real_time"]["delays_found"], round(100 * v["real_time"]["precision"], 2), v["real_time"]["unused"], v["hindsight"]["delays_found"]) for k, v in rows.items()}, flush=True)
    return out


def times(folder):
    from argparse import Namespace

    from src.extra_features import CLEAN, PERIODS, load
    f, _, _ = load(Namespace(features="data/processed/features_v1.parquet", raw="data/raw/flights.csv", bts=folder), tuple(range(1, 13)))
    np.save(CLEAN / "cut.npy", f["cut"][np.load(CLEAN / "meta.npz")["id"].astype(np.int64)])
    for place, (a, b) in PERIODS.items():
        rows, meta = np.flatnonzero(f["used"] & (f["YEAR"] == 2016) & (f["MONTH"] >= a) & (f["MONTH"] <= b)), np.load(place / "meta.npz")
        assert np.array_equal(f["dd"][rows] >= 15, meta["y"] == 1)
        np.save(place / "cut.npy", f["cut"][rows])
        print(place, len(rows), flush=True)


def write(name, value):
    (OUT / "evidence").mkdir(parents=True, exist_ok=True)
    (OUT / "evidence" / name).write_text(json.dumps(value, indent=2))


def run():
    from src import fusion_study as study
    from src.extra_features import CLEAN
    from src.later_2016 import LATER
    from src.selective_fusion import later_scores
    world, later, last = study.World(), later_scores(), np.load(WORK / "scores_july_september.npz")
    x, t = world.booster("model_xgboost_sequence")["october"], np.load(WORK / "scores_tf_main_42.npz")["october"]
    dev, cut = dict(xgboost=x, transformer=t, fusion=(x + t) / 2), np.load(CLEAN / "cut.npy")[world.index["october"]]
    out = {}
    for name, place, s in (("april_june_2016", LATER, dict(xgboost=later["x"], transformer=later["t"], fusion=(later["x"] + later["t"]) / 2)),
                           ("july_september_2016", study.NEW.parent / "unseen_last", dict(xgboost=last["xgboost_sequence"], transformer=last["transformer"], fusion=last["fusion"]))):
        meta = np.load(place / "meta.npz")
        print(name)
        out[name] = compare(dev, world.day["october"], cut, s, meta["y"], meta["day"], np.load(place / "cut.npy"))
    write("real_time_alerts.json", out)


def richer():
    from src.richer import Richer
    from src.richer_final import october
    data, (dev, _) = Richer(), october()
    names = ("plain_xgboost", "current_fusion", "new_fusion")
    s, meta = np.load(WORK / "richer_scores_2016_4.npz"), np.load("data/unseen_final/meta.npz")
    write("real_time_alerts_october_december.json", compare({k: dev[k] for k in names}, data.day[data.october], np.load("data/two_hour_clean/cut.npy")[data.october], {k: s[k] for k in names}, meta["y"], meta["day"], np.load("data/unseen_final/cut.npy")))


if __name__ == "__main__":
    if sys.argv[1] == "times":
        times(sys.argv[2] if len(sys.argv) > 2 else "data/raw/2016")
    else:
        dict(run=run, richer=richer)[sys.argv[1]]()
