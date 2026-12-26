"""Selective fusion: run the Transformer only on flights whose XGBoost score is close to the alert cutoff.

    python -m src.selective_fusion scores    # accuracy at each routing share, from full scores of both frozen models
    python -m src.selective_fusion speed     # real conditional runs on 100,000 flights, median of five

The boundary and every threshold come from October 2015. All later periods were looked at before, so results are exploratory.
Rule fixed before running: take the smallest share whose October AP and F1 are both within 0.10 points of full fusion.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src import flightformer2 as ff
from src import fusion_study as study
from src.later_2016 import LATER, run_transformer
from src.sequence_control import flat
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, OUT, WORK, Memory, confusion, thresholds
from src.two_hour_final import logit

SHARES, FOLDER, TOLERANCE = (0, 5, 10, 15, 20, 30, 50, 100), OUT / "selective", .001
MODEL = WORK / "fit_model_xgboost_sequence_42.ubj"


def later_scores():
    """Both frozen models on April-June 2016."""
    path = WORK / "scores_later_experts.npz"
    if not path.exists():
        parts = open_inputs()
        n = len(parts[0])
        x = np.concatenate([logit(xgb.Booster(model_file=MODEL).inplace_predict(table(parts, np.arange(i, min(i + 200_000, n))))) for i in range(0, n, 200_000)])
        study.NEW = LATER
        np.savez(path, x=x, t=run_transformer("flightformer2_2.pt")[:, 0])
    return dict(np.load(path))


def open_inputs():
    return [np.load(LATER / f"{f}.npy", mmap_mode="r") for f in ("tabular", "live", "legs", "hours")]


def table(parts, index):
    """XGBoost inputs for the chosen rows, in training order."""
    tab, live, legs, hours = (np.asarray(p[index]) for p in parts)
    return np.concatenate([np.nan_to_num(tab, nan=MISSING), np.nan_to_num(live, nan=MISSING), flat(legs, hours)], axis=1).astype(np.float32)


def boundary(x, cut, share):
    return -1. if share == 0 else np.inf if share == 100 else float(np.percentile(np.abs(x - cut), share))


def scores():
    world, later = study.World(), later_scores()
    x, t = world.booster("model_xgboost_sequence"), dict(np.load(WORK / "scores_tf_main_42.npz"))
    y, day = dict(world.y), dict(world.day)
    meta = np.load(LATER / "meta.npz")
    x["april_june_2016"], t["april_june_2016"], y["april_june_2016"], day["april_june_2016"] = later["x"], later["t"], meta["y"], meta["day"]
    parts = ("october", "november_december", "unseen_2016", "april_june_2016")
    cut = thresholds(y["october"], x["october"])["best_f1"]
    models, cuts, out = {}, {}, {}
    metrics = lambda p, s, c: dict(ap=float(average_precision_score(y[p], s)), roc_auc=float(roc_auc_score(y[p], s)), **confusion(y[p], s >= c))
    for share in SHARES:
        edge = boundary(x["october"], cut, share)
        inside = {p: np.abs(x[p] - cut) <= edge for p in parts}
        mix = {p: np.where(inside[p], (x[p] + t[p]) / 2, x[p]) for p in parts}
        for p in parts:
            assert np.array_equal(mix[p][~inside[p]], x[p][~inside[p]])
        cuts[share], models[share] = thresholds(y["october"], mix["october"])["best_f1"], mix
        out[share] = dict(boundary=None if np.isinf(edge) else edge, threshold=cuts[share], **{p: dict(share_routed=float(inside[p].mean()), **metrics(p, mix[p], cuts[share])) for p in parts})
        if 0 < share < 100:  # the same number of flights picked at random
            runs = []
            for seed in range(5):
                rng = np.random.default_rng(seed)
                pick = {p: rng.permutation(len(x[p])) < inside[p].sum() for p in ("october", "april_june_2016")}
                r = {p: np.where(pick[p], (x[p] + t[p]) / 2, x[p]) for p in pick}
                runs.append(metrics("april_june_2016", r["april_june_2016"], thresholds(y["october"], r["october"])["best_f1"]))
            out[share]["random_april_june"] = {m: [float(np.mean([r[m] for r in runs])), float(np.std([r[m] for r in runs]))] for m in ("ap", "f1")}
    full = out[100]["october"]
    chosen = next(s for s in SHARES if out[s]["october"]["ap"] >= full["ap"] - TOLERANCE and out[s]["october"]["f1"] >= full["f1"] - TOLERANCE)
    # Flights left to XGBoost: how often full fusion would have changed a wrong or a right alert.
    missed = {}
    for share in (10, 20, 50):
        p = "april_june_2016"
        away = np.abs(x[p] - cut) > out[share]["boundary"]
        a, b = (x[p] >= cut) == (y[p] == 1), (models[100][p] >= cuts[100]) == (y[p] == 1)
        missed[share] = dict(left_to_xgboost=int(away.sum()), xgboost_wrong=int((away & ~a).sum()), fusion_would_fix=int((away & ~a & b).sum()), fusion_would_break=int((away & a & ~b).sum()))
    name = {s: f"route_{s}" for s in SHARES}
    pairs = [(name[s], "route_100") for s in SHARES if s != 100] + [(name[s], "route_0") for s in SHARES if s not in (0, 100)]
    tests = {p: compare(y[p], day[p], {name[s]: models[s][p] for s in SHARES}, {name[s]: cuts[s] for s in SHARES}, pairs) for p in parts[2:]}
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "scores.json").write_text(json.dumps(dict(xgboost_cutoff=cut, tolerance=TOLERANCE, chosen_on_october=chosen, shares=out, confident_flights=missed, tests=tests), indent=2))
    for s, r in out.items():
        print(s, {p: (round(100 * r[p]["share_routed"], 1), round(100 * r[p]["ap"], 2), round(100 * r[p]["f1"], 2), round(100 * r[p]["accuracy"], 2)) for p in parts}, r.get("random_april_june"), flush=True)
    print("chosen", chosen, missed)
    for m in ("ap", "f1"):
        for r in tests["april_june_2016"][m]:
            print(m, r["comparison"], f"{100 * r['difference']:+.2f}", [round(100 * v, 2) for v in r["ci95"]], round(r["p_holm"], 4))


@torch.inference_mode()
def speed():
    saved = json.loads((FOLDER / "scores.json").read_text())
    parts, cut = open_inputs(), saved["xgboost_cutoff"]
    booster = xgb.Booster(model_file=MODEL)
    booster.set_param(dict(nthread=2))
    data, setting = ff.Source("data/raw/flights.csv"), study.load(OUT / "flightformer2.json")["setting"]
    data.scale(study.fold_rows(data))
    data.temporal = setting["temporal"]
    model = ff.make_model(data, setting)
    model.load_state_dict(torch.load(WORK / "flightformer2_2.pt", weights_only=True))
    model.eval()
    study.NEW = LATER
    study.swap_to_2016(data)
    index = np.sort(np.random.default_rng(42).choice(len(parts[0]), 100_000, replace=False))
    full = dict(np.load(WORK / "scores_later_experts.npz"))

    def run(edge):
        x = logit(booster.inplace_predict(table(parts, index)))
        inside = np.flatnonzero(np.abs(x - cut) <= edge)
        out = x.copy()
        if len(inside):
            out[inside] = (x[inside] + ff.score(model, data, index[inside])[:, 0]) / 2
        return out, inside
    edges = {s: (-1. if s == 0 else np.inf if s == 100 else saved["shares"][str(s)]["boundary"]) for s in SHARES}
    run(np.inf), run(np.inf)  # warm up both models and the file cache
    times, rows = {s: [] for s in SHARES}, {}
    for _ in range(5):  # rounds over all settings, so that a slow moment does not hit one setting only
        for s in SHARES:
            started = perf_counter()
            run(edges[s])
            times[s].append(perf_counter() - started)
    for s in SHARES:
        with Memory() as memory:
            out, inside = run(edges[s])
        expected = np.where(np.isin(np.arange(len(index)), inside), (full["x"][index] + full["t"][index]) / 2, full["x"][index])
        assert np.abs(out - expected).max() < 1e-3
        rows[s] = dict(seconds_per_100k=float(np.median(times[s])), runs=times[s], share_routed=len(inside) / len(index), peak_mib=memory.peak)
    for s in SHARES:
        rows[s]["times_xgboost"] = rows[s]["seconds_per_100k"] / rows[0]["seconds_per_100k"]
        print(s, {k: v for k, v in rows[s].items() if k != "runs"}, [round(v, 2) for v in rows[s]["runs"]], flush=True)
    (FOLDER / "speed.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    dict(scores=scores, speed=speed)[sys.argv[1]]()
