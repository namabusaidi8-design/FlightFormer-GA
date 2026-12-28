"""Fusion weight, calibration, alert policies and Selective Fusion for the new version. No model is trained again.

    python -m src.richer_policy run       # needs src.richer_final and src.alerts times

Fitted on 1-14 October 2015 and chosen on 15-28 October. The 2016 quarters were used before, so their numbers are exploratory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from src.evidence import SPLIT, Rule
from src.richer import FOLDER, GROUPS, Richer
from src.richer_ablation import Quarter
from src.richer_final import PERIODS, october
from src.two_hour_compare import WORK, confusion, thresholds
from src.two_hour_final import logit, sigmoid

QUARTERS = PERIODS | {"2016_4": "Oct-Dec 2016"}
CUTS = dict(zip(QUARTERS, ("unseen", "unseen_later", "unseen_last", "unseen_final")))
BUDGETS, BATCH = (0, 10, 20, 30, 50, 75, 100), 15  # percent, minutes
AP_LOSS, F1_LOSS = .001, .002  # largest accepted loss on 15-28 October
CONTEXT = ["INBOUND_ARRIVED", "INBOUND_ARR_DELAY", "AIRCRAFT_READY_LATE", "AIRCRAFT_STATUS", "AIRCRAFT_BUFFER", "ORIGIN_OVERDUE_SHARE", "LOAD_ORIGIN_BACKLOG", "TREND_ORIGIN_MEAN_30", "WX_ORIGIN_CATEGORY", "WX_ORIGIN_THUNDER", "FX_ORIGIN_WORST_CATEGORY", "TURN_SUPPORT", "HIST_ORIGIN_HOUR_COUNT_28", "SCHEDULED_DEPARTURE"]


def ece(y, p, bins=15):
    """Expected calibration error with equal-width bins."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    return float(np.abs(np.bincount(b, weights=p, minlength=bins) - np.bincount(b, weights=y, minlength=bins)).sum() / n.sum())


def quality(y, s):
    p = np.clip(sigmoid(s), 1e-6, 1 - 1e-6)
    return dict(ap=float(average_precision_score(y, s)), log_loss=float(log_loss(y, p)), brier=float(brier_score_loss(y, p)), ece=ece(y, p))


def strict(priority, batch, budget):
    """Top `budget` percent of every decision batch. Only flights of the same batch are compared; the rounding rest moves to the next
    batch, so the total never exceeds the budget. Ties go to the flight that comes first."""
    if not 0 <= budget <= 100:
        raise ValueError("Budget must be between 0 and 100")
    priority = np.asarray(priority, dtype=float)
    if not np.isfinite(priority).all():
        raise ValueError("Priorities must be finite")
    pick, order = np.zeros(len(priority), dtype=bool), np.lexsort((np.arange(len(priority)), -priority, batch))
    _, start, size = np.unique(np.asarray(batch)[order], return_index=True, return_counts=True)
    allowed = np.diff(np.floor(np.cumsum(size) * budget / 100 + 1e-9).astype(int), prepend=0)
    for i, k, n in zip(start, allowed, size):
        pick[order[i:i + min(k, n)]] = True
    return pick


class Router:
    """Small tree model of how much the Transformer helps a flight (Brier score), from what is known before the Transformer runs."""

    def __init__(self, x, t, y, context, cut):
        self.cut = cut
        benefit = (sigmoid(x) - y) ** 2 - (sigmoid((x + t) / 2) - y) ** 2
        self.model = xgb.train(dict(max_depth=3, eta=.1, min_child_weight=2000, subsample=.8, reg_lambda=10, seed=42, nthread=2), xgb.DMatrix(self.inputs(x, context), benefit * 100), 100)

    def inputs(self, x, context):
        return np.column_stack([x, np.abs(x - self.cut), context]).astype(np.float32)

    def rank(self, x, context):
        return self.model.inplace_predict(self.inputs(x, context)).astype(float)


def load():
    """Scores, labels, context and decision batches: October 2015 and the four quarters of 2016."""
    data, (dev, y) = Richer(tuple(GROUPS)), october()
    cols = np.array([data.columns.index(c) for c in CONTEXT])
    context = np.concatenate([data.rows(data.october[i:i + 200_000], np.arange(len(data.columns)))[:, cols] for i in range(0, len(data.october), 200_000)])
    out = dict(october=dict(x=dev["new_xgboost"], t=dev["new_transformer"], y=y, day=data.day[data.october], context=context, batch=np.load("data/two_hour_clean/cut.npy")[data.october] // BATCH))
    for period, folder in CUTS.items():
        q, s = Quarter(period), np.load(WORK / f"richer_scores_{period}.npz")
        context = np.concatenate([q.table(slice(i, i + 200_000))[:, cols] for i in range(0, q.n, 200_000)])
        out[period] = dict(x=s["new_xgboost"].astype(float), t=s["new_transformer"].astype(float), y=q.meta["y"], day=q.meta["day"], context=context, batch=np.load(Path("data") / folder / "cut.npy") // BATCH)
    return out


def split(d, keep):
    return {k: v[keep] for k, v in d.items()}


def run():
    sets = load()
    early, late = (split(sets["october"], k) for k in (sets["october"]["day"] < SPLIT, sets["october"]["day"] >= SPLIT))
    fuse, tests = lambda d, w=.5: (1 - w) * d["x"] + w * d["t"], dict(late_october=late) | {k: sets[k] for k in QUARTERS}
    out = dict(weights={w: {k: float(average_precision_score(d["y"], fuse(d, w))) for k, d in tests.items()} for w in (.3, .4, .5, .6, .7)})
    print("weights", {w: {k: round(100 * v, 2) for k, v in r.items()} for w, r in out["weights"].items()}, flush=True)

    # Probabilities: does a correction fitted on early October hold later?
    s = fuse(early)
    line, step = LogisticRegression(C=1e6).fit(s[:, None], early["y"]), IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(s, early["y"])
    maps = dict(none=lambda v: v, sigmoid=lambda v: line.decision_function(v[:, None]), isotonic=lambda v: logit(step.predict(v)))
    out["calibration"] = {n: {k: quality(d["y"], f(fuse(d))) for k, d in tests.items()} for n, f in maps.items()}
    for n, r in out["calibration"].items():
        print(n, {k: (round(v["brier"], 5), round(v["log_loss"], 5), round(v["ece"], 4)) for k, v in r.items()}, flush=True)

    # Alert policies, all fixed on 1-28 October.
    d = sets["october"]
    y, s = d["y"], fuse(d)
    order = np.argsort(-s, kind="stable")
    found = np.cumsum(y[order], dtype=np.int64)
    precision, recall = found / np.arange(1, len(y) + 1), found / found[-1]
    at = lambda i: float(s[order][i])
    policies = {"Best F1 (main)": thresholds(y, s)["best_f1"], "Find 70% of delays": at(np.flatnonzero(recall >= .7)[0]), "70% of alerts correct": at(np.flatnonzero(precision >= .7)[-1]),
                "Highest accuracy": at(int((2 * found - np.arange(1, len(y) + 1)).argmax())), "A missed delay costs 3 false alarms": at(int((3 * found - (np.arange(1, len(y) + 1) - found)).argmax()))}
    out["policies"] = {n: dict(score=float(sigmoid(c)), **{k: confusion(q["y"], fuse(q) >= c) for k, q in (dict(october=d) | {k: sets[k] for k in QUARTERS}).items()}) for n, c in policies.items()}
    for n, r in out["policies"].items():
        print(n, round(r["score"], 3), {k: tuple(round(100 * v[m], 1) for m in ("precision", "recall", "f1", "accuracy")) for k, v in r.items() if k != "score"}, flush=True)

    # Selective Fusion with an exact budget in every 15-minute batch.
    main = thresholds(early["y"], early["x"])["best_f1"]
    rules, router = {k: Rule(early["x"], early["t"], early["y"], k) for k in ("distance", "bands")}, Router(early["x"], early["t"], early["y"], early["context"], main)
    ranks = dict(distance=lambda q: -rules["distance"].rank(q["x"]), bands=lambda q: -rules["bands"].rank(q["x"]), context=lambda q: router.rank(q["x"], q["context"]), random=lambda q: np.random.default_rng(1).random(len(q["x"])))
    out["selective"] = {}
    for name, rank in ranks.items():
        out["selective"][name] = {}
        r = {k: rank(q) for k, q in (dict(early=early) | tests).items()}
        for budget in BUDGETS:
            mix = lambda k, q: np.where(strict(r[k], q["batch"], budget), fuse(q), q["x"])
            cut, row = thresholds(early["y"], mix("early", early))["best_f1"], {}
            for k, q in tests.items():
                m, used = mix(k, q), strict(r[k], q["batch"], budget).mean()
                assert used <= budget / 100 + 1e-9
                row[k] = dict(share=float(used), ap=float(average_precision_score(q["y"], m)), brier=float(brier_score_loss(q["y"], sigmoid(m))), **confusion(q["y"], m >= cut))
            out["selective"][name][budget] = row
            print(name, budget, {k: (round(100 * v["share"], 1), round(100 * v["ap"], 2), round(100 * v["f1"], 2)) for k, v in row.items()}, flush=True)
    full = out["selective"]["bands"][100]["late_october"]
    fits = [(b, -r["late_october"]["ap"], n) for n in ("distance", "bands", "context") for b, r in out["selective"][n].items() if full["ap"] - r["late_october"]["ap"] <= AP_LOSS and full["f1"] - r["late_october"]["f1"] <= F1_LOSS]
    budget, _, name = min(fits)
    out["chosen"] = dict(budget=budget, rule=name)
    (FOLDER / "policy.json").write_text(json.dumps(out, indent=2))
    router.model.save_model(WORK / "richer_router.ubj")
    print("chosen", out["chosen"], "router uses", sorted(router.model.get_score(importance_type="gain").items(), key=lambda v: -v[1])[:6], "POLICY DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    globals()[sys.argv[1]]()
