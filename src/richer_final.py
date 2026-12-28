"""Does FlightFormer-Fusion improve with richer inputs? One test on October-December 2016.

    python -m src.richer_final fit      # XGBoost with current and new inputs (after src.richer_transformer train)
    python -m src.richer_final check    # January-September 2016 with the same code; exploratory
    python -m src.richer_final score    # October-December 2016, once (VALIDATION_PLAN_OCT_DEC_2016.md)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src import flightformer2 as ff
from src.richer import FOLDER, GROUPS, Richer
from src.richer_transformer import SETTING, RicherSource
from src.sequence_control import flat
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, WORK, boost, confusion, predict, thresholds
from src.two_hour_final import Settings, logit, sigmoid

LINKED = Path("data/linked")
PERIODS = {"2016_1": "Jan-Mar 2016", "2016_2": "Apr-Jun 2016", "2016_3": "Jul-Sep 2016"}
PAIRS = [("new_fusion", "current_fusion"), ("new_fusion", "new_xgboost"), ("new_fusion", "new_transformer"), ("new_fusion", "plain_xgboost"), ("current_fusion", "plain_xgboost"), ("new_xgboost", "current_xgboost"), ("new_transformer", "current_transformer")]
PLAIN = 102  # the first columns: table and live inputs, no sequences


def fit():
    choice = json.loads((FOLDER / "choice.json").read_text())["xgboost"]
    for name, groups, columns, rounds, params in (("plain", (), PLAIN, Settings.rounds, Settings.params), ("current", (), None, Settings.rounds, Settings.params), ("new", tuple(GROUPS), None, choice["rounds"], dict(eta=choice["eta"]))):
        path = WORK / f"richer_xgboost_{name}.ubj"
        if path.exists():
            continue
        data = Richer(groups)
        cols = np.arange(columns or len(data.columns))
        model = boost(data, data.fit, cols, 0., rounds, 42, **params)
        s = logit(predict(data, model, data.october, cols))
        np.save(WORK / f"richer_xgboost_{name}_october.npy", s)
        model.save_model(path)
        print(name, len(cols), "October AP", average_precision_score(data.y[data.october], s), flush=True)


def october():
    """October scores of every model, for the thresholds."""
    data = Richer()
    rows, y = data.october, data.y[data.october]
    out = {f"{n}_xgboost": np.load(WORK / f"richer_xgboost_{n}_october.npy") for n in ("plain", "current", "new")}
    for n in ("current", "new"):
        t = np.load(WORK / f"richer_{n}_scores.npz")
        at = np.searchsorted(t["row"], rows)
        assert np.array_equal(t["row"][at], rows)
        out[f"{n}_transformer"] = t["score"][at]
        out[f"{n}_fusion"] = (out[f"{n}_xgboost"] + out[f"{n}_transformer"]) / 2
    return out, y


def scores(period):
    """All models on one 2016 period."""
    folder, out = LINKED / period, {}
    parts = [np.load(folder / f"{f}.npy", mmap_mode="r") for f in ("tabular", "live", "legs", "hours", "extra", "weather")]
    n = len(parts[0])

    def table(i, new):
        tab, live, legs, hours, extra, weather = (np.asarray(p[i:i + 200_000]) for p in parts)
        more = [np.nan_to_num(q, nan=MISSING) for q in ((extra, weather) if new else ())]
        return np.concatenate([np.nan_to_num(tab, nan=MISSING), np.nan_to_num(live, nan=MISSING), flat(legs, hours), *more], axis=1).astype(np.float32)
    for name in ("plain", "current", "new"):
        model = xgb.Booster(model_file=WORK / f"richer_xgboost_{name}.ubj")
        out[f"{name}_xgboost"] = logit(np.concatenate([model.inplace_predict(table(i, name == "new")[:, :PLAIN if name == "plain" else None]) for i in range(0, n, 200_000)]))
    for name in ("current", "new"):
        data, saved = RicherSource(new=name == "new"), np.load(WORK / f"richer_{name}_scores.npz")
        data.low, data.high, data.mean, data.std = (saved[k] for k in ("low", "high", "mean", "std"))
        data.temporal, model = True, ff.make_model(data, SETTING)
        model.load_state_dict(torch.load(WORK / f"richer_{name}.pt", weights_only=True))
        data.table, data.live, data.cats, data.sequences = parts[0], parts[1], np.load(folder / "tokens.npy", mmap_mode="r"), parts[2:4]
        data.more = parts[4:6] if name == "new" else []
        out[f"{name}_transformer"] = ff.score(model.eval(), data, np.arange(n))[:, 0].astype(np.float64)
        out[f"{name}_fusion"] = (out[f"{name}_xgboost"] + out[f"{name}_transformer"]) / 2
    return out, np.load(folder / "meta.npz"), np.isfinite(np.asarray(parts[5][:, 1]))


def report(models, meta, seen, cuts):
    y, bad, out = meta["y"], meta["suspect"], {}
    for k, s in models.items():
        p, ap = np.clip(sigmoid(s), 1e-6, 1 - 1e-6), lambda q: float(average_precision_score(y[q], s[q]))
        out[k] = dict(ap=ap(slice(None)), roc_auc=float(roc_auc_score(y, s)), log_loss=float(log_loss(y, p)), brier=float(brier_score_loss(y, p)), **confusion(y, s >= cuts[k]),
                      ap_aircraft_hidden=ap(bad), ap_others=ap(~bad), ap_weather=ap(seen), ap_no_weather=ap(~seen), months={int(m): ap(meta["month"] == m) for m in np.unique(meta["month"])})
        print(f"{k:22s} AP {out[k]['ap']:.4f} F1 {out[k]['f1']:.4f} P {out[k]['precision']:.4f} R {out[k]['recall']:.4f} acc {out[k]['accuracy']:.4f} AUC {out[k]['roc_auc']:.4f} weather {out[k]['ap_weather']:.4f} none {out[k]['ap_no_weather']:.4f}", flush=True)
    return out


def main(final):
    path = FOLDER / ("october_december_2016.json" if final else "january_september_2016.json")
    if final and path.exists():
        raise SystemExit("October-December 2016 was already scored. It is scored once.")
    dev, y = october()
    cuts = {k: thresholds(y, v)["best_f1"] for k, v in dev.items()}
    result = dict(october_2015={k: float(average_precision_score(y, v)) for k, v in dev.items()}, thresholds=cuts, periods={})
    print({k: round(100 * v, 2) for k, v in result["october_2015"].items()}, flush=True)
    for period in (("2016_4",) if final else PERIODS):
        models, meta, seen = scores(period)
        np.savez_compressed(WORK / f"richer_scores_{period}.npz", **{k: v.astype(np.float32) for k, v in models.items()})
        print(period, len(meta["y"]), "delayed", meta["y"].mean(), "with weather", seen.mean(), flush=True)
        tests = compare(meta["y"], meta["day"], models, cuts, PAIRS, draws=5000 if final else 2000)
        result["periods"][period] = dict(rows=len(meta["y"]), delayed=float(meta["y"].mean()), hidden=float(meta["suspect"].mean()), weather_share=float(seen.mean()), models=report(models, meta, seen, cuts), significance=tests)
        for m in ("ap", "f1"):
            for r in tests[m]:
                print("  ", m, r["comparison"], f"{100 * r['difference']:+.2f}", [round(100 * v, 2) for v in r["ci95"]], f"Holm p {r['p_holm']:.4f}", flush=True)
        path.write_text(json.dumps(result, indent=2))
    if final:
        a, f = (next(r for r in tests[m] if r["comparison"] == "new_fusion - current_fusion") for m in ("ap", "f1"))
        result["accepted"] = bool(a["difference"] >= .005 and a["ci95"][0] > 0 and f["difference"] >= -.002)
        path.write_text(json.dumps(result, indent=2))
        print("new version accepted:", result["accepted"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    dict(fit=fit, check=lambda: main(False), score=lambda: main(True))[sys.argv[1]]()
