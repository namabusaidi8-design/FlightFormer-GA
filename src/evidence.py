"""Where Fusion helps, and whether Selective Fusion routes flights well.

    python -m src.evidence disagreement   who is right when XGBoost and the Transformer differ, and what Fusion fixes or breaks
    python -m src.evidence routing        two routing rules against random picks, at six budgets
    python -m src.evidence timing         ten paired real runs at three sizes (needs routing first)

Everything is decided on October 2015. The routing rules are learned on 1-14 October and compared on 15-28 October, because the
score bands need outcomes. No rule looks at a Transformer score or an outcome when it routes a flight.
"""
import json
import platform
import sys
from time import perf_counter

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src import flightformer2 as ff
from src import fusion_study as study
from src.later_2016 import LATER
from src.selective_fusion import MODEL, later_scores, open_inputs, table
from src.significance_blocks import compare
from src.two_hour_compare import OUT, WORK, Memory, confusion, thresholds
from src.two_hour_final import logit, sigmoid

FOLDER, BUDGETS, LIMIT, SPLIT = OUT / "evidence", (0, 10, 20, 30, 50, 100), .001, 288  # 288 is 15 October


def write(name, value):
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / f"{name}.json").write_text(json.dumps(value, indent=2))


def experts():
    """Log-odds, labels and days of both frozen models on every scored period."""
    world, later, meta = study.World(), later_scores(), np.load(LATER / "meta.npz")
    x, t = world.booster("model_xgboost_sequence"), dict(np.load(WORK / "scores_tf_main_42.npz"))
    x["april_june_2016"], t["april_june_2016"] = later["x"], later["t"]
    y, day = dict(world.y) | dict(april_june_2016=meta["y"]), dict(world.day) | dict(april_june_2016=meta["day"])
    return world, x, {k: t[k] for k in x}, y, day


# ---- who is right -----------------------------------------------------------------------------
def four_groups(y, x, t, f, cuts):
    """Flights by which model is right, and what Fusion does with them."""
    right = {k: (s >= cuts[k]) == (y == 1) for k, s in (("xgboost", x), ("transformer", t), ("fusion", f))}
    a, b, c, n = right["xgboost"], right["transformer"], right["fusion"], len(y)
    out = {}
    for name, k in (("both_correct", a & b), ("only_xgboost", a & ~b), ("only_transformer", ~a & b), ("both_wrong", ~a & ~b)):
        row = {}
        for kind, z in (("delayed", y == 1), ("on_time", y == 0)):
            q = k & z
            row[kind] = dict(flights=int(q.sum()), per_10000=float(1e4 * q.sum() / n), fusion_correct=int((q & c).sum()), fusion_wrong=int((q & ~c).sum()))
        out[name] = row
    assert sum(r[k]["flights"] for r in out.values() for k in r) == n
    late, early = y == 1, y == 0
    change = dict(delays_rescued=int((late & ~a & c).sum()), delays_newly_missed=int((late & a & ~c).sum()),
                  false_alarms_removed=int((early & ~a & c).sum()), false_alarms_added=int((early & a & ~c).sum()))
    change["net_fewer_errors"] = change["delays_rescued"] - change["delays_newly_missed"] + change["false_alarms_removed"] - change["false_alarms_added"]
    return dict(flights=n, groups=out, fusion_vs_xgboost=change | {f"{k}_per_10000": 1e4 * v / n for k, v in change.items()}, agree=float((a == b).mean()))


def rates_of(found, checked, late):
    """Precision and recall, or None when nothing was checked or nothing was late."""
    return dict(checked=int(checked), delays_found=int(found), false_alarms=int(checked - found), precision=found / checked if checked else None, recall=found / late if late else None)


def found_in_top(y, day, score, share):
    """Offline reference: delays among each day's highest-risk flights, ranked with hindsight over the whole day.

    A real alert must be sent before later flights have a score; src.alerts simulates that.
    """
    hit = total = 0
    for d in np.unique(day):
        k = np.flatnonzero(day == d)
        n = int(round(share * len(k)))
        hit, total = hit + int(y[k][np.argsort(-score[k], kind="stable")[:n]].sum()), total + n
    return rates_of(hit, total, int(y.sum()))


def clock_hour(scheduled):
    """Local departure hour from the timetable (HHMM). The DEP_HOUR input is a category number, not an hour."""
    scheduled = np.asarray(scheduled, dtype=float)
    ok = np.isfinite(scheduled) & (scheduled >= 0)
    return np.where(ok, np.where(ok, scheduled, 0) // 100 % 24, np.nan)


def disagreement():
    world, x, t, y, day = experts()
    flight = world.data.y  # row position is the flight's identity; check it once against the saved ids
    ids = np.load(WORK / "meta.npz")["id"][world.index["october"]]
    assert len(np.unique(ids)) == len(ids) == len(x["october"]) == len(t["october"]) and np.array_equal(flight[world.index["october"]], y["october"])
    f = {p: (x[p] + t[p]) / 2 for p in x}
    cuts = dict(zip(("xgboost", "transformer", "fusion"), (thresholds(y["october"], s["october"])["best_f1"] for s in (x, t, f))))
    out = dict(thresholds={k: float(sigmoid(v)) for k, v in cuts.items()}, periods={}, alert_budget={})
    for p in x:
        out["periods"][p] = four_groups(y[p], x[p], t[p], f[p], cuts)
        out["alert_budget"][p] = {str(int(1000 * s)): {k: found_in_top(y[p], day[p], v[p], s) for k, v in (("xgboost", x), ("transformer", t), ("fusion", f))} for s in (.05, .1, .2)}
    # Groups fixed before looking: morning or evening departure, incoming flight landed or not.
    cols = [world.data.columns.index(c) for c in ("SCHEDULED_DEPARTURE", "INBOUND_ARRIVED")]
    hour, landed = world.rows("october", np.array(cols)).T
    hour = clock_hour(hour)
    groups = {"Morning (before 12:00)": hour < 12, "Evening (from 18:00)": hour >= 18, "Incoming flight landed": landed == 1, "Incoming flight still to land": landed == 0, "No incoming-flight information": landed < 0}
    out["october_groups"] = {}
    for name, k in groups.items():
        part = {s: v["october"][k] for s, v in (("x", x), ("t", t), ("f", f))}
        r = four_groups(y["october"][k], part["x"], part["t"], part["f"], cuts)
        out["october_groups"][name] = dict(flights=r["flights"], delayed=float(y["october"][k].mean()), agree=r["agree"], **r["fusion_vs_xgboost"],
                                           xgboost_ap=float(average_precision_score(y["october"][k], part["x"])), fusion_ap=float(average_precision_score(y["october"][k], part["f"])))
    write("disagreement", out)
    for p, r in out["periods"].items():
        print(p, "agree", round(r["agree"], 4), r["fusion_vs_xgboost"])
        print("   ", {k: {z: (v[z]["flights"], v[z]["fusion_correct"]) for z in v} for k, v in r["groups"].items()})
    for p in ("october", "april_june_2016"):
        print(p, {s: {k: (v["delays_found"], round(100 * v["precision"], 1)) for k, v in r.items()} for s, r in out["alert_budget"][p].items()})
    print(json.dumps(out["october_groups"], indent=1))


# ---- routing ----------------------------------------------------------------------------------
class Rule:
    """Picks flights from the XGBoost score alone. Fitted on 1-14 October, then frozen.

    Repeated score values can make bands collapse, so equal edges are merged and empty bands dropped. Bands with fewer than `support`
    flights are pulled towards the average gain. With fewer than two usable bands the distance rule is used.
    """

    def __init__(self, x, t, y, kind, support=1000):
        x, t, y = np.asarray(x, dtype=float), np.asarray(t, dtype=float), np.asarray(y)
        if not len(x) or not (np.isfinite(x).all() and np.isfinite(t).all()):
            raise ValueError("Routing needs at least one flight and finite scores")
        self.kind, self.cut = kind, thresholds(y, x)["best_f1"] if y.any() else float(x.max())
        if kind == "bands":
            self.edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
            band = np.searchsorted(self.edges, x, side="right")
            gain = (sigmoid(x) - y) ** 2 - (sigmoid((x + t) / 2) - y) ** 2
            self.count = np.bincount(band, minlength=len(self.edges) + 1)
            total = np.bincount(band, weights=gain, minlength=len(self.count))
            weight = np.minimum(self.count / support, 1)
            self.gain = weight * total / np.maximum(self.count, 1) + (1 - weight) * gain.mean()
            if (self.count >= support).sum() < 2:
                self.kind = "distance"
            self.place = np.empty(len(self.gain))
            self.place[np.argsort(-self.gain, kind="stable")] = np.arange(len(self.gain))
        self.widest = max(float(np.abs(x - self.cut).max()) * 2, 1e-9)
        self.order = np.sort(self.rank(x))

    def rank(self, x):
        """Small values go to the Transformer first."""
        x = np.asarray(x, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Routing needs finite scores")
        near = np.abs(x - self.cut)
        return near if self.kind == "distance" else self.place[np.searchsorted(self.edges, x, side="right")] + np.minimum(near / self.widest, .999)

    def limit(self, budget):
        if not 0 <= budget <= 100:
            raise ValueError("Budget must be between 0 and 100")
        count = int(round(budget / 100 * len(self.order)))
        return -1. if count == 0 else np.inf if budget == 100 else float(self.order[count - 1])

    def pick(self, x, budget):
        return self.rank(x) <= self.limit(budget)


def frozen_rules(x, t, y, day):
    early = day["october"] < SPLIT
    return {k: Rule(x["october"][early], t["october"][early], y["october"][early], k) for k in ("distance", "bands")}


def routing():
    world, x, t, y, day = experts()
    early, rules = day["october"] < SPLIT, frozen_rules(x, t, y, day)
    late = {**{p: np.ones(len(y[p]), dtype=bool) for p in x if p != "october"}, "october": ~early}
    join = lambda p, k: np.where(k, (x[p] + t[p]) / 2, x[p])
    out = dict(bands_gain=rules["bands"].gain.tolist(), early_flights=int(early.sum()), late_flights=int((~early).sum()), rules={}, random={})
    keep = {}
    for name, rule in rules.items():
        out["rules"][name] = {}
        for budget in BUDGETS:
            line = thresholds(y["october"][early], join("october", rule.pick(x["october"], budget))[early])["best_f1"]
            row = dict(limit=None if budget == 100 else rule.limit(budget), alert_threshold=line)
            for p in x:
                k, s = rule.pick(x[p], budget), late[p]
                mixed = join(p, k)
                keep[name, budget, p] = mixed[s], line
                row[p] = dict(share_routed=float(k[s].mean()), ap=float(average_precision_score(y[p][s], mixed[s])), **confusion(y[p][s], mixed[s] >= line))
            out["rules"][name][str(budget)] = row
            print(name, budget, {p: (round(100 * row[p]["share_routed"], 1), round(100 * row[p]["ap"], 3), round(100 * row[p]["f1"], 2)) for p in x}, flush=True)
    for budget in BUDGETS[1:-1]:  # the same number of flights as the distance rule, picked at random
        runs = []
        for seed in range(10):
            rng, row = np.random.default_rng(seed), {}
            pick = {p: rng.permutation(len(x[p])) < rules["distance"].pick(x[p], budget).sum() for p in ("october", "april_june_2016")}
            line = thresholds(y["october"][early], join("october", pick["october"])[early])["best_f1"]
            for p in pick:
                s, mixed = late[p], join(p, pick[p])
                row[p] = [float(average_precision_score(y[p][s], mixed[s])), confusion(y[p][s], mixed[s] >= line)["f1"]]
            runs.append(row)
        out["random"][str(budget)] = {p: dict(ap_mean=float(np.mean([r[p][0] for r in runs])), ap_sd=float(np.std([r[p][0] for r in runs], ddof=1)), f1_mean=float(np.mean([r[p][1] for r in runs])),
                                              f1_sd=float(np.std([r[p][1] for r in runs], ddof=1))) for p in runs[0]}
        print("random", budget, out["random"][str(budget)], flush=True)
    full = out["rules"]["distance"]["100"]["october"]["ap"]
    out["loss_on_late_october"] = {n: {b: full - r["october"]["ap"] for b, r in v.items()} for n, v in out["rules"].items()}
    fits = [(int(b), n) for n, v in out["loss_on_late_october"].items() for b, loss in v.items() if loss <= LIMIT and b != "100"]
    out["passes_limit"] = [dict(budget=b, rule=n) for b, n in sorted(fits)]
    out["chosen"] = dict(zip(("budget", "rule"), min(fits, key=lambda v: (v[0], out["loss_on_late_october"][v[1]][str(v[0])])))) if fits else dict(budget=100, rule="distance")
    out["tests"] = {}
    for p in ("october", "april_june_2016"):
        s = late[p]
        names = {f"{n}_{b}": keep[n, b, p] for n in rules for b in BUDGETS[1:-1]} | dict(full=keep["distance", 100, p], xgboost=keep["distance", 0, p])
        out["tests"][p] = compare(y[p][s], day[p][s], {k: v[0] for k, v in names.items()}, {k: v[1] for k, v in names.items()},
                                  [(f"{n}_{b}", "full") for n in rules for b in BUDGETS[1:-1]] + [(f"bands_{b}", f"distance_{b}") for b in BUDGETS[1:-1]], block=7 if p != "october" else 1)
    write("routing", out)
    print("band gains", [round(1e4 * v, 2) for v in rules["bands"].gain])
    print("loss", {n: {b: round(100 * v, 3) for b, v in r.items()} for n, r in out["loss_on_late_october"].items()}, "passes", out["passes_limit"], "chosen", out["chosen"])
    for r in out["tests"]["april_june_2016"]["ap"]:
        print(r["comparison"], round(100 * r["difference"], 3), [round(100 * v, 3) for v in r["ci95"]], round(r["p_holm"], 4))


# ---- timing -----------------------------------------------------------------------------------
@torch.inference_mode()
def timing():
    """Reads prepared inputs, runs XGBoost, routes, runs the Transformer on the routed flights only, and merges."""
    world, x, t, y, day = experts()
    rules = frozen_rules(x, t, y, day)
    saved = json.loads((FOLDER / "routing.json").read_text())
    parts, booster = open_inputs(), xgb.Booster(model_file=MODEL)
    booster.set_param(dict(nthread=2))
    data, setting = ff.Source("data/raw/flights.csv"), study.load(OUT / "flightformer2.json")["setting"]
    data.scale(study.fold_rows(data))
    data.temporal = setting["temporal"]
    model = ff.make_model(data, setting)
    model.load_state_dict(torch.load(WORK / "flightformer2_2.pt", weights_only=True))
    model.eval()
    study.NEW = LATER
    study.swap_to_2016(data)
    settings = [("distance", b) for b in BUDGETS] + [("bands", b) for b in BUDGETS[1:-1]]
    limits = {(n, b): rules[n].limit(b) for n, b in settings}

    def run(index, name, budget):
        s = logit(booster.inplace_predict(table(parts, index)))
        k = np.flatnonzero(rules[name].rank(s) <= limits[name, budget])
        out = s.copy()
        if len(k):
            out[k] = (s[k] + ff.score(model, data, index[k])[:, 0]) / 2
        return out, k
    rng, result = np.random.default_rng(42), {}
    for size in (10_000, 50_000, 100_000):
        index = np.sort(rng.choice(len(parts[0]), size, replace=False))
        for _ in range(2):
            run(index, "distance", 100), run(index, "distance", 0)
        times = {s: [] for s in settings}
        for trial in range(10):
            for s in (settings if trial % 2 == 0 else settings[::-1]):  # alternate the order
                started = perf_counter()
                run(index, *s)
                times[s].append(perf_counter() - started)
        full, result[str(size)] = np.array(times["distance", 100]), {}
        for s in settings:
            with Memory() as memory:
                out, k = run(index, *s)
            want = np.where(np.isin(np.arange(size), k), (x["april_june_2016"][index] + t["april_june_2016"][index]) / 2, x["april_june_2016"][index])
            assert np.abs(out - want).max() < 1e-3
            v = np.array(times[s])
            ratio = full / v
            draws = np.median(ratio[np.random.default_rng(0).integers(0, 10, (5000, 10))], axis=1)
            row = dict(seconds=v.tolist(), median=float(np.median(v)), middle_half=np.percentile(v, [25, 75]).tolist(), flights_per_second=float(size / np.median(v)), share_routed=len(k) / size,
                       peak_mib=memory.peak, speedup_vs_full=float(np.median(ratio)), speedup_ci95=np.percentile(draws, [2.5, 97.5]).tolist())
            result[str(size)][f"{s[0]}_{s[1]}"] = row
            print(size, s, round(row["median"], 3), [round(q, 3) for q in row["middle_half"]], "routed", round(row["share_routed"], 3), "speedup", round(row["speedup_vs_full"], 2), [round(q, 2) for q in row["speedup_ci95"]], flush=True)
    cpu = next((line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "unknown")
    write("timing", dict(machine=dict(cpu=cpu, cores=2, gpu="none", ram_gb=8, threads=2, transformer_batch=8192, python=platform.python_version(), torch=torch.__version__, xgboost=xgb.__version__, numpy=np.__version__),
                         trials=10, sample_seed=42, chosen=saved["chosen"], sizes=result))
    print("TIMING DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    dict(disagreement=disagreement, routing=routing, timing=timing)[sys.argv[1]]()
