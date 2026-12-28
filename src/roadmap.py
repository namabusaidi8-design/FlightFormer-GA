"""Second round of Fusion checks. Set TWO_HOUR_WORK and TWO_HOUR_OUT to the corrected folders.

    python -m src.roadmap gate        calibration and adaptive gates, fitted on July-September out-of-fold scores
    python -m src.roadmap ablation    fusion without temporal attention, block lengths, subgroups, curves, examples
    python -m src.roadmap lengths     1, 2, 4 and 8 previous flights
    python -m src.roadmap retune      Transformer settings on corrected data (January-June fit, July score)

Models are chosen on October 2015. Periods already scored are reported as exploratory.
"""
import json
import sys

import numpy as np
import polars as pl
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve
from torch import nn

from src import flightformer2 as ff
from src import live_features as live
from src.clean_aircraft import AIRCRAFT as HIDDEN
from src.fusion_study import SETS, World, blend, report, significance, transformer, write
from src.improve import LAG
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, OUT, WORK, best_f1, boost, predict, thresholds
from src.two_hour_final import Settings, logit, sigmoid

SAFE = ["DEP_HOUR", "DAY_OF_WEEK", "SCHEDULED_TIME", "DEPARTURES_HOUR", "FLIGHT_HISTORY_COUNT", "FLIGHT_RATE_28D", "ROUTE_RATE_30D", "ORIGIN_OVERDUE_SHARE",
        "ORIGIN_DEP_MEAN_60", "DEST_OVERDUE_SHARE", "SYSTEM_OVERDUE_SHARE", "ORIGIN_TAXI_OUT_90"]  # nothing that depends on the aircraft


def experts(world):
    read = lambda f: {p: np.load(WORK / f)[p] for p in SETS}
    return world.booster("model_xgboost_sequence"), read("scores_tf_main_42.npz")


def out_of_fold(world):
    """July-September scores from experts trained on January-June only."""
    path = WORK / "summer_scores.npz"
    data = world.data
    summer = np.flatnonzero((data.month >= 7) & (data.month <= 9) & data.usable)
    if not path.exists():
        cols = np.arange(len(data.columns))
        model = boost(data, np.flatnonzero((data.day <= 181 - LAG) & data.usable), cols, 0., Settings.rounds, 42, **Settings.params)
        np.savez(path, x=logit(predict(data, model, summer, cols)), t=np.load(WORK / "ff2.npy", mmap_mode="r")[summer, 0].astype(np.float64))
    saved = np.load(path)
    return summer, saved["x"], saved["t"], data.y[summer].astype(np.float64), data.day[summer]


def context(rows, x, t, scale=None, inputs=True):
    raw = rows.astype(np.float64)
    raw[raw == MISSING] = np.nan
    z = np.column_stack([np.clip(raw, -1e4, 1e4)] * int(inputs) + [np.abs(x - t), (x + t) / 2])
    if scale is None:
        scale = np.nanmean(z, 0), np.nanstd(z, 0) + 1e-9
    return np.clip(np.nan_to_num((z - scale[0]) / scale[1]), -6, 6).astype(np.float32), scale


def train_gate(z, x, t, y, day, hidden, decay=1e-4):
    """w(x) from a logistic gate (hidden=0) or a small network, early-stopped on the last three weeks."""
    torch.manual_seed(42)
    late = day >= 249
    fit, held = np.flatnonzero(~late & (day < 249 - LAG)), np.flatnonzero(late)
    net = nn.Linear(z.shape[1], 1) if not hidden else nn.Sequential(nn.Linear(z.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1))
    last = net if not hidden else net[-1]
    nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)  # start from equal weights
    Z, X, T, Y = (torch.from_numpy(np.asarray(v, dtype=np.float32)) for v in (z, x, t, y))
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=decay)
    loss_of = lambda ix: nn.functional.binary_cross_entropy_with_logits((w := torch.sigmoid(net(Z[ix])[:, 0])) * T[ix] + (1 - w) * X[ix], Y[ix])
    best, state, stale = np.inf, None, 0
    for _ in range(30):
        order = torch.from_numpy(np.random.default_rng(_).permutation(fit))
        for i in range(0, len(order), 8192):
            optimizer.zero_grad()
            loss_of(order[i:i + 8192]).backward()
            optimizer.step()
        with torch.no_grad():
            now = float(loss_of(torch.from_numpy(held)))
        if now < best - 1e-6:
            best, state, stale = now, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale == 4:
                break
    net.load_state_dict(state)
    return lambda q: torch.sigmoid(net(torch.from_numpy(q))[:, 0]).detach().numpy().astype(np.float64)


def quality(y, s):
    p = np.clip(sigmoid(s), 1e-6, 1 - 1e-6)
    return dict(ap=float(average_precision_score(y, s)), best_f1=best_f1(y, s), log_loss=float(log_loss(y, p)), brier=float(brier_score_loss(y, p)))


def gate():
    world = World()
    x, t = experts(world)
    summer, sx, st, sy, sday = out_of_fold(world)
    print("summer AP", average_precision_score(sy, sx), average_precision_score(sy, st), average_precision_score(sy, sx + st), flush=True)
    models = {"equal": blend(x, t)}
    # Calibration, each map fitted on July-September.
    platt = lambda s: LogisticRegression(C=1e6).fit(s[:, None], sy)
    a, b, c = platt(sx), platt(st), platt((sx + st) / 2)
    models["platt_each_then_equal"] = {p: (a.decision_function(x[p][:, None]) + b.decision_function(t[p][:, None])) / 2 for p in SETS}
    models["platt_after_fusion"] = {p: c.decision_function(models["equal"][p][:, None]) for p in SETS}
    iso = lambda s: IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(s, sy)
    a, b, c = iso(sx), iso(st), iso((sx + st) / 2)
    models["isotonic_each_then_equal"] = {p: (logit(a.predict(x[p])) + logit(b.predict(t[p]))) / 2 for p in SETS}
    models["isotonic_after_fusion"] = {p: logit(c.predict(models["equal"][p])) for p in SETS}
    # Best fixed weight on the same summer data.
    grid = np.arange(0, 1.01, .05)
    w = float(grid[np.argmax([average_precision_score(sy, (1 - v) * sx + v * st) for v in grid])])
    models["best_fixed_weight"] = blend(x, t, w)
    cols = np.array([world.data.columns.index(n) for n in SAFE])
    share = {}
    for name, hidden, inputs in (("gate_logistic", 0, True), ("gate_network_8", 8, True), ("gate_network_16", 16, True), ("gate_network_32", 32, True), ("gate_no_context", 16, False)):
        z, scale = context(world.data.rows(summer, cols), sx, st, inputs=inputs)
        run = train_gate(z, sx, st, sy, sday, hidden)
        models[name], share[name] = {}, {}
        for p in SETS:
            v = run(context(world.rows(p, cols), x[p], t[p], scale, inputs)[0])
            models[name][p] = v * t[p] + (1 - v) * x[p]
            share[name][p] = [float(q) for q in np.percentile(v, [5, 50, 95])]
    out = {k: {p: quality(world.y[p], v[p]) for p in SETS} for k, v in models.items()}
    chosen = max(out, key=lambda k: out[k]["october"]["ap"])
    for k, v in out.items():
        print(f"{k:26s}", {p: (round(100 * r["ap"], 2), round(100 * r["best_f1"], 2), round(r["log_loss"], 4), round(r["brier"], 4)) for p, r in v.items()}, flush=True)
    gates = [k for k in models if k.startswith("gate")]
    best_gate = max(gates, key=lambda k: out[k]["october"]["ap"])
    write("gate", dict(fixed_weight=w, chosen_on_october=chosen, best_gate=best_gate, transformer_share_5_50_95=share, models=out,
                       tests=significance(world, {k: models[k] for k in ("equal", best_gate, "best_fixed_weight")}, [(best_gate, "equal"), ("best_fixed_weight", "equal")])))
    curve = {}
    for k in ("equal", "platt_after_fusion"):
        p = sigmoid(models[k]["unseen_2016"])
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 16)))
        place = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        curve[k] = [[float(p[place == i].mean()), float(world.y["unseen_2016"][place == i].mean())] for i in range(len(edges) - 1)]
    write("reliability", curve)
    np.savez(WORK / "summer_platt.npz", coef=np.r_[platt((sx + st) / 2).coef_[0], platt((sx + st) / 2).intercept_])
    print("GATE DONE", chosen, best_gate, flush=True)


def ablation():
    world = World()
    x, t = experts(world)
    n = world.data.sizes[0]
    plain = world.booster("model_xgboost")
    from src.unseen_score import transformer_outputs
    flat = np.load(WORK / "ff2_no_temporal.npy", mmap_mode="r")
    path = WORK / "scores_tf_no_temporal.npz"
    if not path.exists():
        np.savez(path, october=flat[world.index["october"], 0].astype(np.float64), november_december=flat[world.index["november_december"], 0].astype(np.float64),
                 unseen_2016=transformer_outputs("data/raw/flights.csv", "_no_temporal")[:, 0].astype(np.float64))
    quiet = dict(np.load(path))
    models = dict(fusion=blend(x, t), no_temporal_attention=blend(x, quiet), no_sequences_anywhere=blend(plain, quiet), xgboost_sequence=x, transformer=t, xgboost=plain)
    pairs = [("fusion", k) for k in models if k != "fusion"]
    out = dict(models={k: report(world, v) for k, v in models.items()}, tests=significance(world, models, pairs))
    cuts = {k: thresholds(world.y["october"], v["october"])["best_f1"] for k, v in models.items()}
    out["block_lengths"] = {str(b): {p: compare(world.y[p], world.day[p], {k: v[p] for k, v in models.items()}, cuts, pairs, block=b, draws=2000)["ap"] for p in SETS[1:]} for b in (1, 3, 7, 14)}
    write("ablation", out)
    for k, v in out["models"].items():
        print(f"{k:26s}", {p: (round(100 * r["ap"], 2), round(100 * r["f1"], 2)) for p, r in v.items()}, flush=True)
    # Subgroups on January-March 2016.
    part, y = "unseen_2016", world.y["unseen_2016"]
    clean = pl.read_parquet("data/processed/features_v1.parquet", columns=["AIRLINE", "ORIGIN_AIRPORT", "MONTH"]).filter(pl.col("MONTH") <= 9)
    get = lambda c: world.rows(part, np.array([world.data.columns.index(c)]))[:, 0]
    labels = {c: clean[c].unique().sort().to_list() for c in ("AIRLINE", "ORIGIN_AIRPORT")}
    code = {c: get(c).astype(int) for c in labels}
    from src.evidence import clock_hour
    hour, landed = clock_hour(get("SCHEDULED_DEPARTURE")), get("INBOUND_ARRIVED")
    from src.unseen_2016 import NEW
    month = np.load(NEW / "meta.npz")["month"]
    top = np.argsort(-np.bincount(code["ORIGIN_AIRPORT"]))[:10]
    groups = {"month": {m: month == i for i, m in ((1, "January"), (2, "February"), (3, "March"))},
              "departure": {"Night, 0-5": hour < 6, "Morning, 6-11": (hour >= 6) & (hour < 12), "Afternoon, 12-17": (hour >= 12) & (hour < 18), "Evening, 18-23": hour >= 18},
              "airline": {labels["AIRLINE"][i - 1]: code["AIRLINE"] == i for i in np.unique(code["AIRLINE"]) if i},
              "airport": {labels["ORIGIN_AIRPORT"][i - 1]: code["ORIGIN_AIRPORT"] == i for i in top if i},
              "aircraft information": {"Incoming flight landed": landed == 1, "Incoming flight still to land": landed == 0, "No information": landed == MISSING}}
    rows = []
    for kind, members in groups.items():
        for name, k in members.items():
            if k.sum() > 5000:
                rows.append(dict(kind=kind, group=name, flights=int(k.sum()), delayed=float(y[k].mean()), **{m: float(average_precision_score(y[k], models[m][part][k])) for m in ("xgboost", "xgboost_sequence", "transformer", "fusion")}))
    write("subgroups", rows)
    print("fusion ahead of XGBoost in", sum(r["fusion"] > r["xgboost"] for r in rows), "of both parts in", sum(r["fusion"] > max(r["xgboost_sequence"], r["transformer"]) for r in rows), "of", len(rows), flush=True)
    curves = {}
    for k in ("xgboost", "transformer", "xgboost_sequence", "fusion"):
        p, r, _ = precision_recall_curve(y, models[k][part])
        grid = np.linspace(.005, 1, 200)
        curves[k] = np.interp(grid, r[::-1], np.maximum.accumulate(p)[::-1]).tolist()
    write("pr_curve", dict(recall=np.linspace(.005, 1, 200).tolist(), precision=curves, prevalence=float(y.mean())))
    # One flight fusion gets right that a part gets wrong, and one it gets wrong, from November-December.
    part, y = "november_december", world.y["november_december"]
    pf, px, pt = (models[k][part] >= cuts[k] for k in ("fusion", "xgboost_sequence", "transformer"))
    names = ["FLIGHT_RATE_28D", "CHAIN_CARRIED_DELAY", "CHAIN_LAST_DELAY", "ORIGIN_OVERDUE_SHARE", "ORIGIN_DEP_MEAN_60", "SCHEDULED_DEPARTURE"]
    cols, rng, examples = np.array([world.data.columns.index(c) for c in names]), np.random.default_rng(0), {}
    for label, k in (("fixes_transformer", (y == 1) & pf & px & ~pt), ("fixes_xgboost", (y == 1) & pf & ~px & pt), ("misses_delay", (y == 1) & ~pf & ~px & ~pt), ("false_alarm", (y == 0) & pf & px & pt)):
        i = int(rng.choice(np.flatnonzero(k)))
        v = world.data.rows(world.index[part][[i]], cols)[0]
        examples[label] = dict(count=int(k.sum()), xgboost=float(sigmoid(x[part][i])), transformer=float(sigmoid(t[part][i])), fusion=float(sigmoid(models["fusion"][part][i])), inputs={a: (None if b == MISSING else round(float(b), 3)) for a, b in zip(names, v)})
    write("examples", dict(thresholds={k: float(sigmoid(cuts[k])) for k in ("fusion", "xgboost_sequence", "transformer")}, cases=examples))
    print("ABLATION DONE", flush=True)


def lengths():
    """XGBoost given 0, 1, 2, 4 or 8 earlier flights, and 0, 1, 2 or 4 airport hours, on one million flights."""
    world = World()
    data, path = world.data, WORK / "legs8.npy"
    if not path.exists():
        raw = pl.read_csv("data/raw/flights.csv", columns=live.RAW, schema_overrides={"ORIGIN_AIRPORT": pl.String, "DESTINATION_AIRPORT": pl.String})
        clean = pl.read_parquet("data/processed/features_v1.parquet", columns=["FLIGHT_ID", "ORIGIN_AIRPORT"])
        ids = clean["FLIGHT_ID"].to_numpy()
        pairs = pl.DataFrame({"RAW": raw["ORIGIN_AIRPORT"].gather(ids), "CLEAN": clean["ORIGIN_AIRPORT"]}).unique()
        codes = {r: c for r, c in pairs.iter_rows() if r != c}
        original = live.leg_sequence
        live.leg_sequence = lambda frame, cut: original(frame, cut, legs=8)
        legs = live.build(raw, codes, sequences=True)[1][ids]
        live.leg_sequence = original
        del raw
        assert np.array_equal(np.asarray(legs[-1000:, :4]), np.load("data/two_hour/legs.npy", mmap_mode="r")[-1000:])
        legs[~data.usable] = 0
        np.save(path, legs[:, 4:].reshape(len(legs), -1).astype(np.float32))
    extra = np.load(path, mmap_mode="r")

    class Long:
        y, columns = data.y, data.columns + [f"LEG{i}_{c}" for i in (5, 6, 7, 8) for c in live.LEG]

        def rows(self, index, cols):
            n = len(data.columns)
            return np.concatenate([data.rows(index, cols[cols < n]), np.asarray(extra[index])[:, cols[cols >= n] - n]], axis=1)
    source, out = Long(), []
    index = np.sort(np.random.default_rng(42).choice(data.fit, 1_000_000, replace=False))
    number = lambda c, tag: int(c[len(tag)]) if c.startswith(tag) and c[len(tag)].isdigit() else 0
    for legs, hours in ((0, 4), (1, 4), (2, 4), (4, 4), (8, 4), (4, 0), (4, 1), (4, 2)):
        cols = np.array([i for i, c in enumerate(source.columns) if number(c, "LEG") <= legs and number(c, "HOUR") <= hours])
        model = boost(source, index, cols, 0., Settings.rounds, 42, **Settings.params)
        s = predict(source, model, data.october, cols)
        out.append(dict(legs=legs, hours=hours, columns=len(cols), october_ap=float(average_precision_score(world.y["october"], s)), october_f1=best_f1(world.y["october"], s)))
        print(out[-1], flush=True)
        write("lengths", out)
    print("LENGTHS DONE", flush=True)


def retune():
    data = ff.Source("data/raw/flights.csv")
    rng = np.random.default_rng(1)
    train = rng.choice(np.flatnonzero((data.month <= 6) & (data.day <= 181 - LAG) & data.usable), 500_000, replace=False)
    july = np.sort(rng.choice(np.flatnonzero(data.month == 7), 150_000, replace=False))
    base, trials = dict(dim=32, layers=2, heads=4, dropout=0., lr=.004, ft=True, temporal=True), []
    path = OUT / "fusion" / "retune.json"
    trials += json.loads(path.read_text()) if path.exists() else []
    done = {(r["label"], r["seed"]) for r in trials}

    def attempt(label, seed=42, **change):
        if (label, seed) in done:
            return
        setting = dict(base, **change)
        model, seconds = ff.fit(data, train, setting, 1, 1024, seed, "retune")
        trials.append(dict(label=label, seed=seed, **setting, july_ap=float(average_precision_score(data.y[july], ff.score(model, data, july)[:, 0])), seconds=seconds))
        print(label, seed, round(trials[-1]["july_ap"], 5), flush=True)
        write("retune", trials)
    for seed in (42, 43, 44):
        attempt("Current settings", seed)
    for label, change in (("No temporal attention", dict(temporal=False)), ("No FT tokens", dict(ft=False)), ("Learning rate 0.002", dict(lr=.002)), ("Learning rate 0.006", dict(lr=.006)), ("Dropout 0.1", dict(dropout=.1)),
                          ("1 layer", dict(layers=1)), ("3 layers", dict(layers=3)), ("2 heads", dict(heads=2)), ("8 heads", dict(heads=8)), ("Dimension 16", dict(dim=16)), ("Dimension 64", dict(dim=64))):
        attempt(label, **change)
    print("RETUNE DONE", flush=True)


def swarm():
    """TreeSHAP of the XGBoost part, per flight, for the plot that shows direction."""
    import xgboost as xgb
    world = World()
    cols = np.arange(len(world.data.columns))
    rows = np.sort(np.random.default_rng(3).choice(world.index["october"], 3000, replace=False))
    x = world.data.rows(rows, cols)
    phi = xgb.Booster(model_file=WORK / "fit_model_xgboost_sequence_42.ubj").predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
    top = np.argsort(-np.abs(phi).mean(0))[:12]
    write("swarm", [dict(name=world.data.columns[i], shap=phi[:, i].round(4).tolist(), value=[None if v == MISSING else round(float(v), 4) for v in x[:, i]]) for i in top])
    print("SWARM DONE", [world.data.columns[i] for i in top], flush=True)


if __name__ == "__main__":
    dict(swarm=swarm, gate=gate, ablation=ablation, lengths=lengths, retune=retune)[sys.argv[1]]()
