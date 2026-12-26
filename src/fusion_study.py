"""Extra evidence for FlightFormer-Fusion. Set TWO_HOUR_WORK and TWO_HOUR_OUT to the corrected folders.

    python -m src.fusion_study quick    weights, thresholds, extra tests, adaptive fusion, whole-model SHAP
    python -m src.fusion_study long     no-aircraft models, Transformer seeds, training sizes, more baselines

Decisions use October 2015 only. January-March 2016 had already been scored when this was written, so
every 2016 number here is exploratory.
"""
import json
import sys
from itertools import combinations
from math import factorial
from time import perf_counter

import numpy as np
import torch
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score

from src import flightformer2 as ff
from src.improve import LAG, OCTOBER_FIRST
from src.sequence_control import NAMES, SequenceData, flat
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, OUT, WORK, best_f1, confusion, fit_once, thresholds
from src.two_hour_final import Data, Settings, logit, sigmoid
from src.unseen_2016 import NEW

STUDY = OUT / "fusion"
AIRCRAFT = ("TURNAROUND", "INBOUND_", "CHAIN_", "LEG")
SETS = ("october", "november_december", "unseen_2016")


def load(p):
    return json.loads(p.read_text())


def write(name, value):
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / f"{name}.json").write_text(json.dumps(value, indent=2))


class World:
    """Labels, days and inputs for October, November-December and 2016."""

    def __init__(self):
        self.data = SequenceData()
        meta = np.load(NEW / "meta.npz")
        self.index = dict(october=self.data.october, november_december=self.data.test)
        self.y = {k: self.data.y[v] for k, v in self.index.items()} | dict(unseen_2016=meta["y"])
        self.day = {k: self.data.day[v] for k, v in self.index.items()} | dict(unseen_2016=meta["day"])
        self.new = None

    def rows(self, part, cols):
        if part != "unseen_2016":
            return self.data.rows(self.index[part], cols)
        if self.new is None:
            tab, live, legs, hours = (np.load(NEW / f"{f}.npy", mmap_mode="r") for f in ("tabular", "live", "legs", "hours"))
            self.new = np.concatenate([np.nan_to_num(tab, nan=MISSING), np.nan_to_num(live, nan=MISSING), flat(np.asarray(legs), np.asarray(hours))], axis=1)
        return self.new[:, cols]

    def booster(self, name, seed=42, mask=None):
        """Log-odds of a saved XGBoost on all three periods, cached."""
        path = WORK / f"scores_{name}_{seed}.npz"
        if not path.exists():
            cols = np.flatnonzero(mask if mask is not None else [1] * len(self.data.columns))
            model = xgb.Booster(model_file=WORK / f"fit_{name}_{seed}.ubj")
            np.savez(path, **{p: logit(model.inplace_predict(self.rows(p, cols))) for p in SETS})
        return dict(np.load(path))


def source():
    return ff.Source("data/raw/flights.csv")


def fold_rows(data):
    return np.flatnonzero((data.day <= OCTOBER_FIRST - LAG) & data.usable)


class NoAircraft(ff.Source):
    """Without any input that depends on which aircraft is assigned."""

    def __init__(self, raw):
        super().__init__(raw)
        self.pick = [i for i, n in enumerate(self.names) if not n.startswith(AIRCRAFT)]
        self.names = [self.names[i] for i in self.pick]
        kinds = [ff.group_of(n) for n in self.names]
        self.groups = [[i for i, k in enumerate(kinds) if k == g] for g in sorted(set(kinds))]
        self.single = [n for n in ff.SINGLE if n in self.names]
        self.sequences, self.shape = self.sequences[1:], ((4, 3),)

    def values(self, index):
        return super().values(index)[:, self.pick]


def swap_to_2016(data):
    data.table, data.live, data.cats = (np.load(NEW / f, mmap_mode="r") for f in ("tabular.npy", "live.npy", "tokens.npy"))
    data.sequences = [np.load(NEW / f, mmap_mode="r") for f in ("legs.npy", "hours.npy")][-len(data.sequences):]


def transformer(name, world, kind=ff.Source, seed=42, train=None, saved=None):
    """Train (or load) the final-period Transformer and score the three periods."""
    path = WORK / f"scores_{name}_{seed}.npz"
    if path.exists():
        return dict(np.load(path))
    data, setting = kind("data/raw/flights.csv"), load(OUT / "flightformer2.json")["setting"]
    train = fold_rows(data) if train is None else train
    seconds = np.nan
    if saved:
        data.scale(train)
        data.temporal = setting["temporal"]
        model = ff.make_model(data, setting)
        model.load_state_dict(torch.load(WORK / saved, weights_only=True))
        model.eval()
    else:
        model, seconds = ff.fit(data, train, setting, 2, 2048, seed, name)
        torch.save(model.state_dict(), WORK / f"{name}_{seed}.pt")
    out = {p: ff.score(model, data, world.index[p])[:, 0].astype(np.float64) for p in SETS[:2]}
    swap_to_2016(data)
    out["unseen_2016"] = ff.score(model, data, np.arange(len(data.table)))[:, 0].astype(np.float64)
    np.savez(path, seconds=seconds, **out)
    print(f"{name} seed {seed}: {seconds:.0f}s October AP {average_precision_score(world.y['october'], out['october']):.4f}", flush=True)
    return dict(np.load(path))


def blend(x, t, w=.5):
    """w is the Transformer's share, in log-odds."""
    return {p: (1 - w) * x[p] + w * t[p] for p in SETS}


def report(world, scores):
    cut = thresholds(world.y["october"], scores["october"])["best_f1"]
    return {p: dict(ap=float(average_precision_score(world.y[p], scores[p])), roc_auc=float(roc_auc_score(world.y[p], scores[p])), **confusion(world.y[p], scores[p] >= cut)) for p in SETS}


def significance(world, models, pairs):
    cuts = {k: thresholds(world.y["october"], v["october"])["best_f1"] for k, v in models.items()}
    return {p: compare(world.y[p], world.day[p], {k: v[p] for k, v in models.items()}, cuts, pairs) for p in SETS[1:]}


# ---- adaptive fusion -------------------------------------------------------------------------
CONTEXT = ["INBOUND_ARRIVED", "TURNAROUND", "CHAIN_CARRIED_DELAY", "CHAIN_LEGS_WAITING", "ORIGIN_OVERDUE_SHARE", "SYSTEM_OVERDUE_SHARE", "FLIGHT_HISTORY_COUNT"]


def context(world, part, x, t, scale=None):
    """What the gate sees: known before departure, plus how much the two models disagree."""
    raw = world.rows(part, np.array([world.data.columns.index(c) for c in CONTEXT])).astype(np.float64)
    gap = raw == MISSING
    raw[gap] = np.nan
    z = np.column_stack([np.clip(raw, -120, 600), np.abs(x - t), (x + t) / 2])
    if scale is None:
        scale = np.nanmean(z, 0), np.nanstd(z, 0) + 1e-9
    z = np.nan_to_num((z - scale[0]) / scale[1])
    return np.column_stack([np.ones(len(z)), z, gap[:, [0, 2]]]), scale


def fit_gate(z, x, t, y, penalty=1e-3):
    def loss(b):
        w = sigmoid(z @ b)
        s = w * x + (1 - w) * t
        p = sigmoid(s)
        grad = z.T @ ((p - y) * (x - t) * w * (1 - w)) / len(y)
        return float(np.mean(np.logaddexp(0, s) - y * s) + penalty * (b[1:] ** 2).sum()), grad + 2 * penalty * np.r_[0, b[1:]]
    return minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x


def gated(b, z, x, t):
    w = sigmoid(z @ b)
    return w * x + (1 - w) * t, w


def adaptive(world, x, t):
    """Judged by leaving out one October week at a time, with a gap around it."""
    y, day = world.y["october"], world.day["october"]
    z, scale = context(world, "october", x["october"], t["october"])
    a, b, weeks = x["october"], t["october"], []
    for start in range(274, 302, 7):
        held = (day >= start) & (day < start + 7)
        fit = (day < start - LAG + 1) | (day >= start + 7 + LAG - 1)
        gate = fit_gate(z[fit], a[fit], b[fit], y[fit])
        grid = np.arange(0, 1.01, .05)
        fixed = grid[np.argmax([average_precision_score(y[fit], (1 - w) * a[fit] + w * b[fit]) for w in grid])]
        ap = lambda s: float(average_precision_score(y[held], s))
        weeks.append(dict(first_day=start, equal=ap((a + b)[held] / 2), best_fixed=ap((1 - fixed) * a[held] + fixed * b[held]), best_fixed_weight=float(fixed), adaptive=ap(gated(gate, z[held], a[held], b[held])[0])))
    gate = fit_gate(z, a, b, y)
    scores, share = {}, {}
    for p in SETS:
        zp = context(world, p, x[p], t[p], scale)[0]
        scores[p], w = gated(gate, zp, x[p], t[p])
        share[p] = [float(v) for v in np.percentile(1 - w, [5, 50, 95])]
    mean = {k: float(np.mean([v[k] for v in weeks])) for k in ("equal", "best_fixed", "adaptive")}
    return scores, dict(october_weeks=weeks, october_mean=mean, chosen=max(mean, key=mean.get), transformer_share_5_50_95=share,
                        gate=dict(zip(["constant", *CONTEXT, "disagreement", "average score", "no arrival info", "no carried delay"], gate.tolist())))


# ---- exact Shapley values of the whole fusion model, by input group --------------------------
def group_shap(world, flights=400, background=20):
    data, setting = source(), load(OUT / "flightformer2.json")["setting"]
    data.scale(fold_rows(data))
    data.temporal = True
    model = ff.make_model(data, setting)
    model.load_state_dict(torch.load(WORK / "flightformer2_2.pt", weights_only=True))
    model.eval()
    booster = xgb.Booster(model_file=WORK / "fit_model_xgboost_sequence_42.ubj")
    rng = np.random.default_rng(7)
    rows, base = (np.sort(rng.choice(world.index["october"], n, replace=False)) for n in (flights, background))
    columns = world.data.columns
    cat_of = dict(AIRLINE="airline_history", ORIGIN_AIRPORT="origin_history", DESTINATION_AIRPORT="destination_history", ROUTE="destination_history", FLIGHT_NUMBER="airline_history",
                  AIRLINE_ROUTE="airline_history")

    def group(name):
        if name in cat_of:
            return cat_of[name]
        return "aircraft" if name.startswith("LEG") else "origin_now" if name.startswith("HOUR") and name[4].isdigit() else ff.group_of(name)
    names = sorted({group(c) for c in columns})
    of_table = np.array([names.index(group(c)) for c in columns])
    of_values = np.array([names.index(ff.group_of(n)) for n in data.names])
    of_cats = np.array([names.index(cat_of.get(c, "schedule")) for c in ("AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "ROUTE", "FLIGHT_NUMBER", "DAY_OF_WEEK", "DEP_HOUR", "PART_OF_DAY")])
    everything = np.arange(len(columns))
    X, B = world.data.rows(rows, everything), world.data.rows(base, everything)
    f, g = data.batch(rows), data.batch(base)
    k = len(names)
    value = np.zeros((2 ** k, flights, 2))
    left, right = np.repeat(np.arange(flights), background), np.tile(np.arange(background), flights)
    of_seq = [names.index("aircraft"), names.index("origin_now")]
    with torch.inference_mode():
        for s in range(2 ** k):
            on = np.array([(s >> i) & 1 for i in range(k)], dtype=bool)
            x = np.where(on[of_table], X[left], B[right])
            m = logit(booster.inplace_predict(x))
            pick = lambda a, b, keep: torch.where(torch.from_numpy(keep), a[left], b[right])
            parts = [pick(f[0], g[0], on[of_cats]), pick(f[1], g[1], on[of_values])] + [f[2 + i][left] if on[of_seq[i]] else g[2 + i][right] for i in range(2)]
            t = np.concatenate([model(*(p[i:i + 8192] for p in parts))[:, 0].numpy() for i in range(0, len(left), 8192)])
            value[s] = np.stack([m, t], 1).reshape(flights, background, 2).mean(1)
    phi = np.zeros((k, flights, 2))
    for i in range(k):
        others = [j for j in range(k) if j != i]
        for size in range(k):
            weight = factorial(size) * factorial(k - size - 1) / factorial(k)
            for chosen in combinations(others, size):
                s = sum(1 << j for j in chosen)
                phi[i] += weight * (value[s | (1 << i)] - value[s])
    whole = phi.mean(2)
    assert np.abs(whole.sum(0) - (value[-1].mean(1) - value[0].mean(1))).max() < 1e-6
    return dict(flights=flights, background=background, groups={n: dict(fusion=float(np.abs(whole[i]).mean()), xgboost=float(np.abs(phi[i, :, 0]).mean()), transformer=float(np.abs(phi[i, :, 1]).mean())) for i, n in enumerate(names)})


def quick():
    world = World()
    x, t = world.booster("model_xgboost_sequence"), transformer("tf_main", world, saved="flightformer2_2.pt")
    n = len(world.data.columns) - len(NAMES)
    plain = world.booster("model_xgboost", mask=[1] * n + [0] * len(NAMES))
    fusion = blend(x, t)
    published = load(OUT / "final" / "unseen.json")["unseen_2016"]["models"]["fusion"]["ap"]
    now = average_precision_score(world.y["unseen_2016"], fusion["unseen_2016"])
    print("Fusion 2016 AP", now, "published", published, flush=True)
    assert abs(now - published) < 2e-4
    curve = [dict(transformer_share=round(float(w), 2), **{p: {k: v for k, v in r.items() if k in ("ap", "roc_auc", "f1")} for p, r in report(world, blend(x, t, w)).items()}) for w in np.arange(0, 1.01, .1)]
    write("weights", curve)
    print([(c["transformer_share"], round(c["october"]["ap"], 4), round(c["unseen_2016"]["ap"], 4)) for c in curve], flush=True)
    y, s = world.y["october"], fusion["october"]
    write("threshold_curve", [dict(flagged_share=q, **{p: confusion(world.y[p], fusion[p] >= np.quantile(s, 1 - q)) for p in SETS}) for q in (.02, .04, .06, .08, .1, .12, .15, .2, .25, .3, .4, .5)])
    gate, summary = adaptive(world, x, t)
    summary["report"] = report(world, gate)
    write("adaptive", summary)
    print("adaptive", summary["october_mean"], summary["chosen"], {p: round(v["ap"], 4) for p, v in summary["report"].items()}, flush=True)
    fit = np.load(WORK / "fit_model_lightgbm_42.npz")
    import lightgbm as lgb
    light = dict(october=logit(fit["october"]), november_december=logit(fit["test"]),
                 unseen_2016=logit(lgb.Booster(model_file=WORK / "fit_model_lightgbm_42.txt").predict(world.rows("unseen_2016", np.arange(n)))))
    models = dict(fusion=fusion, xgboost=plain, lightgbm=light, average=blend(plain, t), adaptive=gate)
    write("extra_tests", significance(world, models, [("fusion", "xgboost"), ("fusion", "lightgbm"), ("fusion", "average"), ("adaptive", "fusion")]))
    np.savez(WORK / "scores_lightgbm.npz", **light)
    shap = group_shap(world)
    write("group_shap", shap)
    print("group SHAP", {k: round(v["fusion"], 3) for k, v in shap["groups"].items()}, flush=True)
    print("QUICK DONE", flush=True)


def long():
    world = World()
    x, t = world.booster("model_xgboost_sequence"), transformer("tf_main", world, saved="flightformer2_2.pt")
    # 1. No aircraft information anywhere.
    keep = [int(not c.startswith(AIRCRAFT)) for c in world.data.columns]
    n = len(keep) - len(NAMES)
    masks = dict(xgboost=keep[:n] + [0] * len(NAMES), xgboost_sequence=keep)
    blind = {}
    for name, mask in masks.items():
        fit_once(world.data, f"model_{name}_blind", mask, 0., 42, Settings)
        blind[name] = world.booster(f"model_{name}_blind", mask=mask)
    blind["transformer"] = transformer("tf_no_aircraft", world, kind=NoAircraft)
    blind["fusion"] = blend(blind["xgboost_sequence"], blind["transformer"])
    write("no_aircraft", dict(models={k: report(world, v) for k, v in blind.items()},
                              tests=significance(world, blind, [("fusion", "xgboost"), ("fusion", "xgboost_sequence"), ("fusion", "transformer")])))
    print("no aircraft", {k: round(average_precision_score(world.y["unseen_2016"], v["unseen_2016"]), 4) for k, v in blind.items()}, flush=True)
    # 2. Random Forest and Logistic Regression.
    baselines(world, n)
    # 3. Transformer seeds, paired with the XGBoost seeds.
    seeds = {}
    for seed in (42, 43, 44):
        a, b = world.booster("model_xgboost_sequence", seed), t if seed == 42 else transformer("tf_seed", world, seed=seed)
        seeds[str(seed)] = {k: report(world, v) for k, v in dict(xgboost_sequence=a, transformer=b, fusion=blend(a, b)).items()}
        write("seeds", seeds)
    print("seeds", {s: round(v["fusion"]["unseen_2016"]["ap"], 4) for s, v in seeds.items()}, flush=True)
    # 4. Training size for both halves of the fusion.
    rng, sizes = np.random.default_rng(42), []
    for rows in (250_000, 1_000_000, 2_500_000, len(world.data.fit)):
        full = rows == len(world.data.fit)
        index = np.sort(rng.choice(world.data.fit, rows, replace=False))
        if full:
            a, b = x, t
        else:
            fit_once(world.data, f"size{rows}_xgboost_sequence", [1] * len(keep), 0., 42, Settings, index)
            a, b = world.booster(f"size{rows}_xgboost_sequence"), transformer(f"tf_size{rows}", world, train=index)
        sizes.append(dict(rows=int(rows), transformer_seconds=float(b["seconds"]), models={k: report(world, v) for k, v in dict(xgboost_sequence=a, transformer=b, fusion=blend(a, b)).items()}))
        write("sizes", sizes)
    print("LONG DONE", flush=True)


def baselines(world, n, keep=None):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from src.features.pipeline import CATEGORIES
    rng, cols, out, scores = np.random.default_rng(42), np.arange(n), {}, {}
    index = np.sort(rng.choice(world.data.fit, 500_000, replace=False))
    X, y = world.data.rows(index, cols), world.data.y[index]
    started = perf_counter()
    forest = RandomForestClassifier(200, max_depth=22, min_samples_leaf=10, max_features="sqrt", n_jobs=2, random_state=42).fit(X, y)
    seconds = perf_counter() - started
    run = lambda f, p: np.concatenate([f(world.rows(p, cols)[i:i + 200_000]) for i in range(0, len(world.y[p]), 200_000)])
    scores["random_forest"] = {p: logit(run(lambda v: forest.predict_proba(v)[:, 1], p)) for p in SETS}
    out["random_forest"] = dict(train_rows=len(index), fit_seconds=seconds, **report(world, scores["random_forest"]))
    del forest
    print("random forest", round(out["random_forest"]["unseen_2016"]["ap"], 4), flush=True)
    names = world.data.columns[:n]
    small = [i for i, c in enumerate(names) if c in CATEGORIES and c not in ("ROUTE", "AIRLINE_ROUTE", "FLIGHT_NUMBER")]
    numeric = [i for i, c in enumerate(names) if c not in CATEGORIES]
    encoder, scaler = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(X[:, small]), StandardScaler()

    def dense(v):
        gap = v[:, numeric] == MISSING
        z = np.where(gap, 0, np.clip(v[:, numeric], -1e5, 1e5))
        return np.concatenate([np.sign(z) * np.log1p(np.abs(z)), z, gap], axis=1).astype(np.float32)
    from scipy import sparse
    scaler.fit(dense(X))
    design = lambda v: sparse.hstack([encoder.transform(v[:, small]), sparse.csr_matrix(np.clip(scaler.transform(dense(v)), -8, 8))], format="csr")
    started = perf_counter()
    linear = LogisticRegression(max_iter=300, C=.1).fit(design(X), y)
    seconds = perf_counter() - started
    scores["logistic_regression"] = {p: np.concatenate([linear.decision_function(design(world.rows(p, cols)[i:i + 100_000])) for i in range(0, len(world.y[p]), 100_000)]) for p in SETS}
    out["logistic_regression"] = dict(train_rows=len(index), fit_seconds=seconds, **report(world, scores["logistic_regression"]))
    print("logistic regression", round(out["logistic_regression"]["unseen_2016"]["ap"], 4), flush=True)
    write("baselines", out)
    if keep is not None:
        keep.update(scores)


if __name__ == "__main__":
    dict(quick=quick, long=long)[sys.argv[1]]()
