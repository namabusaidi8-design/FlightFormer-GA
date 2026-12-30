"""Which new inputs help? XGBoost with sequences, with and without each group, judged on August and October 2015.

    python -m src.richer screen
    python -m src.richer tune
    python -m src.richer build_last [folder of monthly zips]
"""
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score

from src.improve import LAG
from src.sequence_control import SequenceData
from src.two_hour_compare import MISSING, OUT, WORK, best_f1, boost, predict
from src.two_hour_final import Settings

FOLDER = OUT / "richer"
GROUPS = dict(aircraft=("AIRCRAFT_", "TURN_"), airport=("LOAD_", "TREND_", "LIVE_"), history=("HIST_",), weather=("WX_",), forecast=("FX_",))


class Richer(SequenceData):
    """The 146 current inputs, then the new columns. Set TWO_HOUR_WORK to data/linked/2015."""

    def __init__(self, groups=()):
        super().__init__()
        names, files = json.loads((WORK / "extra.json").read_text()), ["extra.npy"]
        if {"weather", "forecast"} & set(groups):
            names, files = names + json.loads((WORK / "weather.json").read_text()), files + ["weather.npy"]
        starts = tuple(p for g in groups for p in GROUPS[g])
        self.take = np.array([i for i, c in enumerate(names) if starts and c.startswith(starts)], dtype=int)
        self.base, self.more = len(self.columns), [np.load(WORK / f, mmap_mode="r") for f in files]
        self.extra = self.more[0]
        self.columns = self.columns + [names[i] for i in self.take]

    def rows(self, index, cols):
        x = super().rows(index, cols[cols < self.base])
        more = np.concatenate([np.asarray(m[index]) for m in self.more], axis=1)[:, self.take[cols[cols >= self.base] - self.base]] if len(self.take) else x[:, :0]
        return np.concatenate([x, np.nan_to_num(more, nan=MISSING)], axis=1)


def folds(data, size=1_000_000):
    """(name, training rows, scored rows) before August and before October."""
    rng = np.random.default_rng(42)
    for name, first, held in (("august", 213, np.flatnonzero(data.month == 8)), ("october", 274, data.october)):
        rows = np.flatnonzero((data.day <= first - LAG) & data.usable)
        yield name, np.sort(rng.choice(rows, min(size, len(rows)), replace=False)), held


def test(label, data, out, rounds=None, file="screen", **changes):
    cols, row = np.arange(len(data.columns)), dict(label=label, columns=len(data.columns))
    for name, fit, held in folds(data):
        s, y = predict(data, boost(data, fit, cols, 0., rounds or Settings.rounds, 42, **(Settings.params | changes)), held, cols), data.y[held]
        hidden = ~data.usable[held] | np.isnan(np.asarray(data.extra[held, 0]))
        near = np.isfinite(np.asarray(data.more[-1][held, 1])) if len(data.more) > 1 else np.zeros(len(held), dtype=bool)
        row[name] = dict(ap=float(average_precision_score(y, s)), f1=best_f1(y, s), ap_no_aircraft=float(average_precision_score(y[hidden], s[hidden])), **(dict(ap_weather_airports=float(average_precision_score(y[near], s[near]))) if near.any() else {}))
    out.append(row)
    print(label, row["columns"], {k: {m: round(100 * v, 2) for m, v in row[k].items()} for k in ("august", "october")}, flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / f"{file}.json").write_text(json.dumps(out, indent=2))


def screen():
    out = []
    for label, groups in (("current inputs", ()), ("aircraft timing", ("aircraft",)), ("airport load", ("airport",)), ("delay history", ("history",)), ("all new", ("aircraft", "airport", "history"))):
        test(label, Richer(groups), out)
    print("SCREEN DONE", flush=True)


def weather():
    """Weather on top of the other new inputs. Coverage depends on which airports were downloaded."""
    out = []
    for label, groups in (("all new + observations", ("aircraft", "airport", "history", "weather")), ("all new + forecasts", ("aircraft", "airport", "history", "forecast")), ("all new + both", ("aircraft", "airport", "history", "weather", "forecast"))):
        test(label, Richer(groups), out, file="weather")
    print("WEATHER DONE", flush=True)


def tune():
    """One XGBoost setting at a time around the current ones, on all new inputs, weather included."""
    data, out = Richer(tuple(GROUPS)), []
    for label, rounds, changes in (("fewer columns per tree", None, dict(colsample_bytree=.4)), ("larger leaves", None, dict(min_child_weight=100)),
                                   ("slower and longer", 800, dict(eta=.03)), ("longer", 700, {}), ("stronger regularisation", None, dict(reg_lambda=30))):
        test(label, data, out, rounds, "tune", **changes)
    print("TUNE DONE", flush=True)


def importance():
    """TreeSHAP of the new XGBoost by group of inputs, on 4,000 October flights."""
    import xgboost as xgb
    data = Richer(tuple(GROUPS))
    rows, cols = np.sort(np.random.default_rng(3).choice(data.october, 4000, replace=False)), np.arange(len(data.columns))
    phi = xgb.Booster(model_file=WORK / "richer_xgboost_new.ubj").predict(xgb.DMatrix(data.rows(rows, cols)), pred_contribs=True)[:, :-1]
    kinds = {"New: aircraft timing": GROUPS["aircraft"], "New: airport load": GROUPS["airport"], "New: delay history": GROUPS["history"], "New: weather observations": GROUPS["weather"], "New: weather forecasts": GROUPS["forecast"],
             "Aircraft's earlier flights": ("LEG", "CHAIN", "INBOUND", "TURNAROUND")}
    names = [next((k for k, v in kinds.items() if c.startswith(v)), "Other current inputs") for c in data.columns]
    groups = {n: float(np.abs(phi[:, [i for i, m in enumerate(names) if m == n]].sum(axis=1)).mean()) for n in dict.fromkeys(names)}
    (FOLDER / "importance.json").write_text(json.dumps(dict(groups=groups, top=[(data.columns[i], float(np.abs(phi[:, i]).mean())) for i in np.argsort(-np.abs(phi).mean(0))[:15]]), indent=2))
    print(groups)


def swarm():
    """TreeSHAP of the final XGBoost, per flight, for the plot that shows direction (3,000 October flights)."""
    import xgboost as xgb
    data = Richer(tuple(GROUPS))
    rows, cols = np.sort(np.random.default_rng(3).choice(data.october, 3000, replace=False)), np.arange(len(data.columns))
    x = data.rows(rows, cols)
    phi = xgb.Booster(model_file=WORK / "richer_xgboost_new.ubj").predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
    top = np.argsort(-np.abs(phi).mean(0))[:10]
    (FOLDER / "swarm.json").write_text(json.dumps([dict(name=data.columns[i], shap=phi[:, i].round(4).tolist(), value=[None if v == MISSING else round(float(v), 4) for v in x[:, i]]) for i in top]))
    print("SWARM DONE", [data.columns[i] for i in top], flush=True)


def build_last():
    """Inputs of October-December 2016, with September rebuilt as a check. Outcomes are not scored here."""
    from pathlib import Path
    from types import SimpleNamespace

    from src import unseen_2016
    unseen_2016.build(SimpleNamespace(features="data/processed/features_v1.parquet", raw="data/raw/flights.csv", bts=sys.argv[2] if len(sys.argv) > 2 else "data/raw/2016"),
                      months=tuple(range(1, 13)), first=610, since=(2016, 8, 28), save=Path("data/unseen_final"), before=Path("data/unseen_last"), overlap=9)


if __name__ == "__main__":
    dict(screen=screen, weather=weather, tune=tune, build_last=build_last, importance=importance, swarm=swarm)[sys.argv[1]]()
