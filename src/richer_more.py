"""More checks of the final version: repeated training, and a model without aircraft inputs.

    python -m src.richer_more transformers   # new Transformer with seeds 43 and 44, and one without aircraft inputs
    python -m src.richer_more trees          # new XGBoost with seeds 43 and 44, and two without aircraft inputs
    python -m src.richer_more score          # everything on the four quarters of 2016 (all used before, so exploratory)
"""
import json
import sys
from time import perf_counter

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src import flightformer2 as ff
from src.clean_aircraft import AIRCRAFT
from src.improve import LAG, OCTOBER_FIRST
from src.richer import FOLDER, GROUPS, Richer
from src.richer_ablation import Quarter as Period
from src.richer_final import PERIODS, logit, october, sigmoid
from src.richer_transformer import SETTING, RicherSource
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, WORK, boost, confusion, predict, thresholds
from src.two_hour_final import Settings

BLIND = (*AIRCRAFT, "AIRCRAFT_", "LEG")  # every input that depends on which aircraft was recorded
CURRENT = 146  # columns before the new inputs
QUARTERS = PERIODS | {"2016_4": "Oct-Dec 2016"}


class BlindSource(RicherSource):
    """The Transformer's inputs with everything about the aircraft always empty."""

    def batch(self, index):
        out = super().batch(index)
        out[1][:, self.aircraft] = float("nan")
        if len(out) > 2:
            out[2][:] = 0
        return out


def transformers():
    for name, kind, seed in (("new_43", RicherSource, 43), ("blind", BlindSource, 42), ("new_44", RicherSource, 44)):
        if (WORK / f"richer_{name}.pt").exists() or name not in (sys.argv[2:] or [name]):
            continue
        data = kind(new=True)
        # Without aircraft inputs no flight has to be left out of training.
        index = np.flatnonzero((data.day <= OCTOBER_FIRST - LAG) & (data.usable | (kind is BlindSource)))
        data.training = True
        model, seconds = ff.fit(data, index, SETTING, 2, 2048, seed, name)
        data.training = False
        rows = np.flatnonzero(data.month >= 10)
        s, k = ff.score(model, data, rows)[:, 0].astype(np.float64), data.month[rows] == 10
        np.savez(WORK / f"richer_{name}_scores.npz", row=rows[k], score=s[k], seconds=seconds, low=data.low, high=data.high, mean=data.mean, std=data.std)
        torch.save(model.state_dict(), WORK / f"richer_{name}.pt")
        print(name, len(index), "October AP", average_precision_score(data.y[rows][k], s[k]), f"{seconds:.0f}s", flush=True)
    print("TRANSFORMERS DONE", flush=True)


def trees():
    choice = json.loads((FOLDER / "choice.json").read_text())["xgboost"]
    slow = (choice["rounds"], dict(eta=choice["eta"]))
    for name, groups, seed, (rounds, params), blind in (("new_43", tuple(GROUPS), 43, slow, False), ("new_44", tuple(GROUPS), 44, slow, False), ("blind_new", tuple(GROUPS), 42, slow, True), ("blind_current", (), 42, (Settings.rounds, Settings.params), True)):
        path = WORK / f"richer_xgboost_{name}.ubj"
        if path.exists():
            continue
        data = Richer(groups)
        cols = np.array([i for i, c in enumerate(data.columns) if not (blind and c.startswith(BLIND))])
        rows, start = np.flatnonzero(data.day <= OCTOBER_FIRST - LAG) if blind else data.fit, perf_counter()
        model = boost(data, rows, cols, 0., rounds, seed, **params)
        s = logit(predict(data, model, data.october, cols))
        np.savez(WORK / f"richer_xgboost_{name}_october.npz", score=s, cols=cols, seconds=perf_counter() - start)
        model.save_model(path)
        print(name, len(cols), len(rows), "October AP", average_precision_score(data.y[data.october], s), f"{perf_counter() - start:.0f}s", flush=True)
    print("TREES DONE", flush=True)


class Quarter(Period):
    """One 2016 quarter, scored with the saved models."""

    def table(self, rows, new=True):
        x = super().table(rows)
        return x if new else x[:, :CURRENT]

    def tree(self, name, cols=None, new=True):
        model = xgb.Booster(model_file=WORK / f"richer_xgboost_{name}.ubj")
        return logit(np.concatenate([model.inplace_predict(self.table(slice(i, i + 200_000), new)[:, cols if cols is not None else slice(None)]) for i in range(0, self.n, 200_000)]))

    def transformer(self, name, kind=RicherSource):
        data, saved = kind(new=True), np.load(WORK / f"richer_{name}_scores.npz")
        data.low, data.high, data.mean, data.std = (saved[k] for k in ("low", "high", "mean", "std"))
        data.temporal, model = True, ff.make_model(data, SETTING)
        model.load_state_dict(torch.load(WORK / f"richer_{name}.pt", weights_only=True))
        data.table, data.live, data.cats, data.sequences, data.more = self.parts[0], self.parts[1], np.load(self.folder / "tokens.npy", mmap_mode="r"), self.parts[2:4], self.parts[4:6]
        return ff.score(model.eval(), data, np.arange(self.n))[:, 0].astype(np.float64)

    def hide_aircraft(self, columns):
        """Table with aircraft inputs empty, for a model that was trained with them."""
        gone = np.array([i for i, c in enumerate(columns) if c.startswith(BLIND)])

        def table(rows, new=True, real=self.table):
            x = real(rows, new)
            x[:, gone] = MISSING
            x[:, [i for i in gone if columns[i].startswith("LEG")]] = 0
            return x
        self.table = table


def summary(y, s, cut):
    p = np.clip(sigmoid(s), 1e-6, 1 - 1e-6)
    return dict(ap=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)), log_loss=float(log_loss(y, p)), brier=float(brier_score_loss(y, p)), **confusion(y, s >= cut))


def dev_scores():
    """October 2015 scores of all models, by name."""
    dev, y = october()
    out = {"xgb_42": dev["new_xgboost"], "tf_42": dev["new_transformer"]}
    data = Richer()
    for seed in (43, 44):
        out[f"xgb_{seed}"] = np.load(WORK / f"richer_xgboost_new_{seed}_october.npz")["score"]
    for name, key in (("new_43", "tf_43"), ("new_44", "tf_44"), ("blind", "tf_blind")):
        t = np.load(WORK / f"richer_{name}_scores.npz")
        at = np.searchsorted(t["row"], data.october)
        assert np.array_equal(t["row"][at], data.october)
        out[key] = t["score"][at]
    out["xgb_blind_new"], out["xgb_blind_current"] = (np.load(WORK / f"richer_xgboost_blind_{n}_october.npz")["score"] for n in ("new", "current"))
    return combine(out), y


def combine(s):
    out = {f"fusion_{k}": (s[f"xgb_{k}"] + s[f"tf_{k}"]) / 2 for k in (42, 43, 44)}
    out |= {f"xgboost_{k}": s[f"xgb_{k}"] for k in (42, 43, 44)} | {f"transformer_{k}": s[f"tf_{k}"] for k in (42, 43, 44)}
    out["fusion_three_seeds"] = sum(out[f"fusion_{k}"] for k in (42, 43, 44)) / 3
    out |= dict(no_aircraft_current_xgboost=s["xgb_blind_current"], no_aircraft_new_xgboost=s["xgb_blind_new"], no_aircraft_new_transformer=s["tf_blind"], no_aircraft_new_fusion=(s["xgb_blind_new"] + s["tf_blind"]) / 2)
    return out


PAIRS = [("fusion_three_seeds", "fusion_42"), ("no_aircraft_new_fusion", "no_aircraft_current_xgboost"), ("no_aircraft_new_fusion", "no_aircraft_new_xgboost"), ("no_aircraft_new_fusion", "main_fusion_aircraft_hidden")]


def score():
    dev, y = dev_scores()
    cuts = {k: thresholds(y, v)["best_f1"] for k, v in dev.items()}
    columns, blind = Richer(tuple(GROUPS)).columns, {n: np.load(WORK / f"richer_xgboost_blind_{n}_october.npz")["cols"] for n in ("new", "current")}
    out = dict(october_2015={k: summary(y, v, cuts[k]) for k, v in dev.items()}, thresholds=cuts, periods={})
    for period in QUARTERS:
        q, old = Quarter(period), np.load(WORK / f"richer_scores_{period}.npz")
        s = {"xgb_42": old["new_xgboost"].astype(float), "tf_42": old["new_transformer"].astype(float)}
        for seed in (43, 44):
            s[f"xgb_{seed}"], s[f"tf_{seed}"] = q.tree(f"new_{seed}"), q.transformer(f"new_{seed}")
        s["xgb_blind_new"], s["xgb_blind_current"] = q.tree("blind_new", blind["new"]), q.tree("blind_current", blind["current"], new=False)
        s["tf_blind"] = q.transformer("blind", BlindSource)
        models, line = combine(s), dict(cuts)
        q.hide_aircraft(columns)  # the main model when a flight has no aircraft information
        models["main_fusion_aircraft_hidden"], line["main_fusion_aircraft_hidden"] = (q.tree("new") + q.transformer("new", BlindSource)) / 2, cuts["fusion_42"]
        np.savez_compressed(WORK / f"richer_more_{period}.npz", **{k: v.astype(np.float32) for k, v in models.items()})
        y4, day = q.meta["y"], q.meta["day"]
        out["periods"][period] = dict(models={k: summary(y4, v, line[k]) for k, v in models.items()}, tests=compare(y4, day, models, line, PAIRS, draws=2000))
        print(period, {k: (round(100 * v["ap"], 2), round(100 * v["f1"], 2)) for k, v in out["periods"][period]["models"].items()}, flush=True)
        (FOLDER / "more.json").write_text(json.dumps(out, indent=2))
    print("SCORE DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    dict(transformers=transformers, trees=trees, score=score)[sys.argv[1]]()
