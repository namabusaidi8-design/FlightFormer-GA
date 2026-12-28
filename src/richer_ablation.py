"""Which new inputs help the hybrid? Both models are trained again without one group of inputs at a time.

    python -m src.richer_ablation run       # one million flights per version; about 80 minutes on two cores
    python -m src.richer_ablation report    # differences with 95% intervals

Every version uses the same flights, settings and seed. Scored on October 2015 and October-December 2016 (used before, so exploratory).
"""
import json
import sys
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src import flightformer2 as ff
from src.improve import LAG, OCTOBER_FIRST
from src.richer import FOLDER, GROUPS, Richer
from src.richer_final import LINKED
from src.richer_transformer import NEW_SINGLE, SETTING, RicherSource, new_group
from src.sequence_control import flat
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, WORK, boost, confusion, predict, thresholds
from src.two_hour_final import logit

SIZE, SAVED = 1_000_000, WORK / "ablation"
VERSIONS = {"all new inputs": (), "without aircraft timing": ("aircraft",), "without airport load": ("airport",), "without delay history": ("history",),
            "without weather and forecasts": ("weather", "forecast"), "current inputs only": tuple(GROUPS)}


def sample(data, count=SIZE):
    """The same random training flights for every version."""
    rows = np.flatnonzero((data.day <= OCTOBER_FIRST - LAG) & data.usable)
    return rows if count >= len(rows) else np.sort(np.random.default_rng(5).choice(rows, count, replace=False))


class Source(RicherSource):
    """The Transformer's inputs without some of the new groups."""

    def __init__(self, dropped=()):
        super().__init__(new=False)
        names = json.loads((WORK / "extra.json").read_text()) + json.loads((WORK / "weather.json").read_text())
        gone = tuple(p for g in dropped for p in GROUPS[g])
        self.take = [i for i, n in enumerate(names) if not (gone and n.startswith(gone))]
        kept, start = [names[i] for i in self.take], len(self.names)
        self.stores, self.names = [np.load(WORK / f, mmap_mode="r") for f in ("extra.npy", "weather.npy")], self.names + kept
        for g in sorted({new_group(n) for n in kept}):
            self.groups.append([start + i for i, n in enumerate(kept) if new_group(n) == g])
        self.single = ff.SINGLE + [n for n in NEW_SINGLE if n in kept]

    def values(self, index):
        return np.concatenate([super().values(index), np.concatenate([m[index] for m in self.stores], axis=1)[:, self.take]], axis=1)


class Quarter:
    """One 2016 quarter in the column order of the trained models."""

    def __init__(self, period="2016_4"):
        self.folder = LINKED / period
        self.parts = [np.load(self.folder / f"{f}.npy", mmap_mode="r") for f in ("tabular", "live", "legs", "hours", "extra", "weather")]
        self.meta, self.n = np.load(self.folder / "meta.npz"), len(self.parts[0])

    def table(self, rows):
        tab, live, legs, hours, *more = (np.asarray(p[rows]) for p in self.parts)
        return np.concatenate([np.nan_to_num(tab, nan=MISSING), np.nan_to_num(live, nan=MISSING), flat(legs, hours), *(np.nan_to_num(m, nan=MISSING) for m in more)], axis=1).astype(np.float32)


def train_both(dropped, rows):
    """Both models without the dropped groups: scores on October 2015 and October-December 2016, and training times."""
    choice, q = json.loads((FOLDER / "choice.json").read_text())["xgboost"], Quarter()
    data, trees = Source(dropped), Richer(tuple(g for g in GROUPS if g not in dropped))
    model, t_seconds = ff.fit(data, rows, SETTING, 2, 2048, 42, "/".join(dropped) or "all")
    t = [ff.score(model, data, trees.october)[:, 0]]
    data.table, data.live, data.cats, data.sequences, data.stores = q.parts[0], q.parts[1], np.load(q.folder / "tokens.npy", mmap_mode="r"), q.parts[2:4], q.parts[4:6]
    t.append(ff.score(model, data, np.arange(q.n))[:, 0])
    del model, data
    cols, every, started = np.arange(len(trees.columns)), Richer(tuple(GROUPS)).columns, perf_counter()
    booster = boost(trees, rows, cols, 0., choice["rounds"], 42, eta=choice["eta"])
    x_seconds, at = perf_counter() - started, [every.index(c) for c in trees.columns]
    x = [logit(predict(trees, booster, trees.october, cols)), logit(np.concatenate([booster.inplace_predict(q.table(slice(i, i + 200_000))[:, at]) for i in range(0, q.n, 200_000)]))]
    return x, t, trees.y[trees.october], q.meta["y"], dict(columns=len(cols), transformer_seconds=t_seconds, xgboost_seconds=x_seconds)


def place(name):
    return SAVED / f"{name.replace(' ', '_')}.npz"


def run():
    SAVED.mkdir(exist_ok=True)
    rows = sample(Richer())
    for name, dropped in VERSIONS.items():
        if place(name).exists():
            continue
        x, t, y, y4, info = train_both(dropped, rows)
        np.savez(place(name), x_october=x[0], t_october=t[0], x_last=x[1], t_last=t[1], **info)
        print(name, info, "October", [round(100 * average_precision_score(y, s), 2) for s in (x[0], t[0], (x[0] + t[0]) / 2)],
              "Oct-Dec 2016", [round(100 * average_precision_score(y4, s), 2) for s in (x[1], t[1], (x[1] + t[1]) / 2)], flush=True)
    print("ABLATION DONE", flush=True)


def report():
    data, meta, out = Richer(), np.load(LINKED / "2016_4" / "meta.npz"), dict(training_flights=SIZE, versions={}, tests={})
    sets = dict(october=(data.y[data.october], data.day[data.october]), last=(meta["y"], meta["day"]))
    fused, cuts = {k: {} for k in sets}, {}
    for name in VERSIONS:
        s, row = np.load(place(name)), {}
        for k, (y, _) in sets.items():
            fused[k][name] = (s[f"x_{k}"].astype(float) + s[f"t_{k}"]) / 2
            cuts.setdefault(name, thresholds(y, fused[k][name])["best_f1"])  # from October 2015, the first set
            row[k] = dict(xgboost=float(average_precision_score(y, s[f"x_{k}"])), transformer=float(average_precision_score(y, s[f"t_{k}"])), fusion=float(average_precision_score(y, fused[k][name])),
                          fusion_f1=confusion(y, fused[k][name] >= cuts[name])["f1"])
        out["versions"][name] = dict(columns=int(s["columns"]), transformer_seconds=float(s["transformer_seconds"]), xgboost_seconds=float(s["xgboost_seconds"]), **row)
    pairs = [("all new inputs", n) for n in VERSIONS if n != "all new inputs"]
    for k, (y, day) in sets.items():
        out["tests"][k] = compare(y, day, fused[k], cuts, pairs, draws=2000, block=7 if k == "last" else 1)
    (FOLDER / "ablation.json").write_text(json.dumps(out, indent=2))
    for k in sets:
        for m in ("ap", "f1"):
            for r in out["tests"][k][m]:
                print(k, m, r["comparison"], f"{100 * r['difference']:+.2f}", [round(100 * v, 2) for v in r["ci95"]], f"Holm p {r['p_holm']:.4f}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    dict(run=run, report=report)[sys.argv[1]]()
