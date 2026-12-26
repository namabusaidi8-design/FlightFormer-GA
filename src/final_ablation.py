"""Fits behind the ablation, the LightGBM baseline, GA sensitivity and the aircraft check.

Same nine training months and settings as src.two_hour_final. Every fit is cached.
Run after `python -m src.flightformer2 train --no-temporal`.
"""
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.two_hour_compare import SEEDS, WORK, best_f1, fit_once
from src.two_hour_final import FINAL, T, Data, Settings, genetic

LGB = dict(objective="binary", learning_rate=.06, num_leaves=255, min_data_in_leaf=100, feature_fraction=.8,
           bagging_fraction=.8, bagging_freq=1, lambda_l2=5, num_threads=2, verbose=-1)
AIRCRAFT = ("TURNAROUND", "INBOUND_", "CHAIN_")


def fit_lightgbm(data, name, mask, seed, index=None):
    path = WORK / f"fit_{name}_{seed}.npz"
    if not path.exists():
        cols, index = data.cols(mask), data.fit if index is None else index
        stored, started = WORK / f"fit_{name}_{seed}.txt", perf_counter()
        if stored.exists():  # a published model: predict only
            model = lgb.Booster(model_file=stored)
        else:
            x = np.empty((len(index), len(cols)), dtype=np.float32)
            for i in range(0, len(index), 200_000):
                x[i:i + 200_000] = data.rows(index[i:i + 200_000], cols)
            started = perf_counter()
            model = lgb.train(dict(LGB, seed=seed), lgb.Dataset(x, data.y[index], free_raw_data=True), Settings.rounds)
            del x
            model.save_model(stored)
        seconds = perf_counter() - started
        out = {k: np.concatenate([model.predict(data.rows(ix[i:i + 200_000], cols)) for i in range(0, len(ix), 200_000)])
               for k, ix in (("october", data.october), ("test", data.test))}
        np.savez(path, seconds=seconds, **out)
        print(name, seed, f"{seconds:.0f}s October AP", round(average_precision_score(data.y[data.october], out["october"]), 4), flush=True)
    return dict(np.load(path))


def ga_sensitivity(data):
    n = data.sizes[0]
    # GA sensitivity, one setting changed at a time around a small search. Judged on October.
    base, yo, rows = dict(main=(12, 8), rates=dict(crossover=.6, mutation=.06), size_cost=.004), data.y[data.october], []
    changes = [("base", {}), ("population 24", dict(main=(24, 8))), ("generations 16", dict(main=(12, 16))),
               ("mutation 0.01", dict(rates=dict(crossover=.6, mutation=.01))), ("mutation 0.15", dict(rates=dict(crossover=.6, mutation=.15))),
               ("crossover 0.9", dict(rates=dict(crossover=.9, mutation=.06))), ("size penalty 0", dict(size_cost=0.)), ("size penalty 0.02", dict(size_cost=.02))]
    sub = np.sort(np.random.default_rng(3).choice(data.fit, 600_000, replace=False))
    for i, (label, change) in enumerate(changes):
        found = genetic(data, Settings.params, FINAL / f"ga_sensitivity_{i}.json", **dict(base, **change))
        saved = fit_once(data, f"gasens{i}", found["mask"], 0., 42, Settings, sub)
        rows.append(dict(change=label, columns=sum(found["mask"]), transformer_outputs=sum(found["mask"][n:]), quality=found["quality"], evaluations=found["evaluations"],
                         search_seconds=found["seconds"], october_ap=float(average_precision_score(yo, saved["october"])), october_f1=best_f1(yo, saved["october"])))
        print(rows[-1], flush=True)
    (FINAL / "ga_sensitivity.json").write_text(json.dumps(rows, indent=2))


def main():
    data, n = Data(), None
    n = data.sizes[0]
    table = [1] * n + [0] * len(T)
    chosen = json.loads((FINAL / "ga_search.json").read_text())
    for seed in SEEDS:
        fit_lightgbm(data, "model_lightgbm", table, seed)
    # Without Transformer outputs: a fresh GA search over the table columns only.
    rates = dict(crossover=chosen["settings"]["crossover"], mutation=chosen["settings"]["mutation"]) if "settings" in chosen else dict(crossover=.6, mutation=.06)
    alone = genetic(data, Settings.params, FINAL / "ga_search_no_transformer.json", allowed=n, rates=rates)
    for seed in SEEDS:
        fit_once(data, "model_xgboost_ga", alone["mask"], 0., seed, Settings)
    # Without aircraft inputs: what remains if the aircraft is not known two hours ahead.
    blind = [int(bit and not c.startswith(AIRCRAFT)) for bit, c in zip(table, data.columns)]
    fit_once(data, "model_xgboost_no_aircraft", blind, 0., 42, Settings)
    # Without temporal attention: the same hybrid fed by the Transformer that lacks the sequence tokens.
    plain = Data("ff2_no_temporal.npy")
    for seed in SEEDS:
        fit_once(plain, "model_hybrid_ga_no_temporal", chosen["mask"], 0., seed, Settings)
    ga_sensitivity(data)
    # SHAP for the final hybrid on October.
    cols = data.cols(chosen["mask"])
    sample = np.sort(np.random.default_rng(5).choice(data.october, 8_000, replace=False))
    x = data.rows(sample, cols)
    values = xgb.Booster(model_file=WORK / "fit_model_hybrid_ga_42.ubj").predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
    np.savez(WORK / "shap_final.npz", values=values, x=x, columns=np.array([data.columns[c] for c in cols]))
    x = data.rows(sample, data.cols(table))
    values = xgb.Booster(model_file=WORK / "fit_model_xgboost_42.ubj").predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
    np.savez(WORK / "shap_xgboost.npz", values=values, x=x, columns=np.array(data.columns[:n]))
    print("finished", flush=True)


if __name__ == "__main__":
    import sys
    ga_sensitivity(Data()) if sys.argv[1:] == ["ga"] else main()
