"""Final two-hour comparison: nine training months, live features and the second Transformer.

Order of decisions, all before November-December is scored:
XGBoost settings (Optuna) and GA features on August and September after training on earlier
months; tuned or default settings, thresholds and blend weight on October.
"""
import json
from time import perf_counter

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src.improve import LAG, NOVEMBER_FIRST, OCTOBER_FIRST
from src.improve_ga import random_like
from src.two_hour_compare import (MISSING, OUT, RANDOM, SEEDS, WORK, best_f1, bootstrap, confusion,
                                  boost, curve, fit_once, predict, thresholds)
from src.optimization.search import evolve

FINAL = OUT / "final"
T = ["T_LATE15", "T_LATE30", "T_LATE60", "T_MINUTES"]


class Settings:
    rounds = 400
    params = dict(eta=.06)


SEARCH_ROUNDS = 200


class Data:
    def __init__(self, outputs="ff2.npy"):
        meta = np.load(WORK / "meta.npz")
        self.y, self.month, self.day = meta["y"], meta["month"], meta["day"]
        self.parts = [np.load(WORK / f, mmap_mode="r") for f in ("tabular.npy", "live.npy", outputs)]
        self.columns = json.loads((WORK / "schema.json").read_text())["columns"] + (WORK / "live.txt").read_text().split("\n") + T
        self.genes = [(c, [i]) for i, c in enumerate(self.columns)]
        self.sizes = [len(self.columns) - len(T), len(T)]
        # Flights whose aircraft must have been swapped in late are never trained on (see src.clean_aircraft).
        self.usable = ~meta["suspect"] if "suspect" in meta else np.ones(len(self.y), bool)
        self.fit = np.flatnonzero((self.day <= OCTOBER_FIRST - LAG) & self.usable)
        self.october = np.flatnonzero((self.month == 10) & (self.day <= NOVEMBER_FIRST - LAG))
        self.test = np.flatnonzero(self.month >= 11)

    def cols(self, mask):
        return np.flatnonzero(mask)

    def rows(self, index, cols):
        """Inputs in the order asked for."""
        cols = np.asarray(cols)
        if np.any(np.diff(cols) < 0):
            order = np.argsort(cols)
            return self.rows(index, cols[order])[:, np.argsort(order)]
        out, start = [], 0
        for part in self.parts:
            here = cols[(cols >= start) & (cols < start + part.shape[1])] - start
            if len(here):
                out.append(np.asarray(part[index])[:, here])
            start += part.shape[1]
        return np.nan_to_num(np.concatenate(out, axis=1), nan=MISSING)


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def cuts_for(y, p):
    cut, precision, recall = curve(y, p)
    flagged = recall * y.sum() / np.maximum(precision, 1e-12)
    correct = 2 * recall * y.sum() - flagged  # accuracy up to a constant
    return dict(thresholds(y, p), most_accurate=float(cut[correct.argmax()]))


def windows(data, rows, seed):
    """Fit on everything before August (then September) with a gap, and score that month."""
    rng, out = np.random.default_rng(seed), []
    for month, first in ((8, 213), (9, 244)):
        fit, held = np.flatnonzero((data.day <= first - LAG) & data.usable), np.flatnonzero(data.month == month)
        out.append((np.sort(rng.choice(fit, rows, replace=False)), np.sort(rng.choice(held, rows // 2, replace=False))))
    return out


def tune(data, cols, trials=50):
    """Optuna on the table columns only, so the settings do not favour the Transformer."""
    path = FINAL / "optuna.json"
    if path.exists():
        return json.loads(path.read_text())
    import optuna
    parts = windows(data, 250_000, 7)

    def objective(trial):
        params = dict(max_depth=trial.suggest_int("max_depth", 4, 11), eta=trial.suggest_float("eta", .03, .25, log=True),
                      min_child_weight=trial.suggest_float("min_child_weight", 3, 300, log=True),
                      subsample=trial.suggest_float("subsample", .5, 1.), colsample_bytree=trial.suggest_float("colsample_bytree", .3, 1.),
                      reg_lambda=trial.suggest_float("reg_lambda", .5, 100, log=True), reg_alpha=trial.suggest_float("reg_alpha", .01, 30, log=True),
                      gamma=trial.suggest_float("gamma", 0, 5))
        total = 0
        for i, (fit, held) in enumerate(parts):
            total += average_precision_score(data.y[held], predict(data, boost(data, fit, cols, 0., SEARCH_ROUNDS, 42, **params), held, cols))
            trial.report(total / (i + 1), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        print(f"optuna {trial.number} {total / 2:.4f}", flush=True)
        return total / 2

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8))
    study.enqueue_trial(dict(max_depth=8, eta=.08, min_child_weight=20, subsample=.8, colsample_bytree=.8, reg_lambda=5, reg_alpha=.01, gamma=0))
    started = perf_counter()
    study.optimize(objective, n_trials=trials)
    result = dict(best=study.best_params, best_ap=study.best_value, default_ap=study.trials[0].value, seconds=perf_counter() - started,
                  trials=[dict(t.params, value=t.value, state=t.state.name) for t in study.trials])
    path.write_text(json.dumps(result, indent=2))
    return result


def genetic(data, params, path=FINAL / "ga_search.json", allowed=None, main=(24, 18), rates=None, size_cost=.004):
    if path.exists():
        return json.loads(path.read_text())
    parts, count, cache = windows(data, 100_000, 8), allowed or len(data.columns), {}
    sample = data.rows(parts[1][0][::5], np.arange(count))
    sample[sample == MISSING] = np.nan
    ranks = np.nan_to_num((sample - np.nanmean(sample, 0)) / np.maximum(np.nanstd(sample, 0), 1e-9))
    twins = np.triu(np.abs(ranks.T @ ranks / len(ranks)) > .95, 1)

    # Hold the samples in memory, since the search reads them hundreds of times.
    ready = [(data.rows(f, np.arange(count)), data.y[f], data.rows(h, np.arange(count)), data.y[h]) for f, h in parts]
    options = dict(dict(objective="binary:logistic", max_depth=8, min_child_weight=20, reg_lambda=5, subsample=.8,
                        colsample_bytree=.8, seed=42), **dict(params, eta=.2))

    def evaluate(indices):
        key = tuple(indices)
        if key not in cache:
            cols, out = np.array(indices), []
            for x, y, xh, yh in ready:
                p = xgb.train(options, xgb.QuantileDMatrix(x[:, cols], y), 50).inplace_predict(xh[:, cols])
                out.append((average_precision_score(yh, p) + best_f1(yh, p)) / 2)
            cache[key] = float(np.mean(out) - size_cost * len(cols) / count - .0002 * twins[np.ix_(cols, cols)].sum())
        return cache[key]

    started, pilots = perf_counter(), []
    base = dict(tournament=3, elite=2, penalty=0.)
    for crossover, mutation in () if rates else ((.8, .01), (.8, .03), (.6, .06)):
        found = evolve(count, dict(base, population=12, generations=5, crossover=crossover, mutation=mutation), 42, evaluate)
        pilots.append(dict(crossover=crossover, mutation=mutation, fitness=found["best_fitness"]))
        print(pilots[-1], flush=True)
    best = rates or max(pilots, key=lambda r: r["fitness"])
    found = evolve(count, dict(base, population=main[0], generations=main[1], crossover=best["crossover"], mutation=best["mutation"]), 43, evaluate)
    mask = [int(i in set(found["indices"])) for i in range(len(data.columns))]
    result = dict(mask=mask, settings=dict(population=main[0], generations=main[1], size_cost=size_cost, **{k: best[k] for k in ("crossover", "mutation")}),
                  quality=evaluate(found["indices"]) + size_cost * len(found["indices"]) / count + .0002 * int(twins[np.ix_(found["indices"], found["indices"])].sum()),
                  selected=[data.columns[i] for i in found["indices"]], pilots=pilots, seconds=perf_counter() - started,
                  evaluations=len(cache), redundant_pairs_all=int(twins.sum()), redundant_pairs_kept=int(twins[np.ix_(found["indices"], found["indices"])].sum()),
                  history=[dict(generation=g["generation"], fitness=g["fitness"], columns=g["count"]) for g in found["generations"]],
                  all_features_fitness=evaluate(list(range(count))),
                  fitness="mean of AP and best F1 on August and September - 0.004 x share of columns - 0.0002 x redundant pairs")
    path.write_text(json.dumps(result, indent=2))
    return result


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    data = Data()
    yo, yt = data.y[data.october], data.y[data.test]
    n = data.sizes[0]
    masks = {"xgboost": [1] * n + [0] * len(T), "hybrid": [1] * len(data.columns)}
    tuned = tune(data, data.cols(masks["xgboost"]))
    # Keep the tuned settings only if they also win on October with the full training data.
    default = fit_once(data, "final_default_xgboost", masks["xgboost"], 0., 42, Settings)
    default_ap = float(average_precision_score(yo, default["october"]))
    standard = Settings.params
    Settings.params = dict(tuned["best"], eta=tuned["best"]["eta"] * SEARCH_ROUNDS / Settings.rounds)
    trial = fit_once(data, "final_tuned_xgboost", masks["xgboost"], 0., 42, Settings)
    tuned_ap = float(average_precision_score(yo, trial["october"]))
    if tuned_ap < default_ap:
        Settings.params = standard
    print("October AP default", default_ap, "tuned", tuned_ap, flush=True)
    ga = genetic(data, Settings.params)
    masks["hybrid_ga"] = ga["mask"]
    masks["ga_no_transformer"] = ga["mask"][:n] + [0] * len(T)
    rng = np.random.default_rng(42)
    masks.update({name: random_like(rng, ga["mask"], data.sizes) for name in RANDOM})
    fits = {}
    for name, mask in masks.items():
        for seed in SEEDS if name not in RANDOM else (42,):
            fits[name, seed] = fit_once(data, f"model_{name}", mask, 0., seed, Settings)
    score = np.asarray(data.parts[2][:, 0], dtype=np.float64)
    fits["transformer", 42] = dict(october=sigmoid(score[data.october]), test=sigmoid(score[data.test]), seconds=np.nan)
    # Combined model: seeds averaged, then mixed with the Transformer using October AP.
    mean = {k: np.mean([logit(fits["hybrid_ga", s][k]) for s in SEEDS], axis=0) for k in ("october", "test")}
    trials = {w: float(average_precision_score(yo, (1 - w) * mean["october"] + w * score[data.october])) for w in np.arange(0, .55, .1).round(1)}
    weight = max(trials, key=trials.get)
    fits["combined", 42] = {k: sigmoid((1 - weight) * mean[k] + weight * score[getattr(data, k)]) for k in ("october", "test")}
    fits["combined", 42]["seconds"] = np.nan

    results, decisions = {}, {}
    for (name, seed), saved in fits.items():
        cuts = cuts_for(yo, saved["october"])
        results.setdefault(name, {})[str(seed)] = dict(
            columns=int(sum(masks[name])) if name in masks else None,
            fit_seconds=None if np.isnan(saved["seconds"]) else float(saved["seconds"]),
            october_ap=float(average_precision_score(yo, saved["october"])), october_f1=best_f1(yo, saved["october"]),
            test_ap=float(average_precision_score(yt, saved["test"])), test_roc_auc=float(roc_auc_score(yt, saved["test"])),
            thresholds=cuts, test={k: confusion(yt, saved["test"] >= t) for k, t in cuts.items()})
        if seed == 42:
            decisions[name] = (saved["test"], cuts["best_f1"])
    pairs = [("hybrid", ("xgboost",)), ("hybrid_ga", ("xgboost",)), ("hybrid_ga", ("hybrid",)), ("hybrid_ga", tuple(RANDOM)),
             ("hybrid_ga", ("ga_no_transformer",)), ("combined", ("xgboost",)), ("combined", ("hybrid_ga",))]
    gap = np.array(data.parts[0][data.test][:, data.columns.index("TURNAROUND")])
    p, cut = decisions["combined"]
    normal = gap >= 25
    summary = dict(results=results, differences=bootstrap(yt, data.day[data.test], pairs, decisions, 1000),
                   blend=dict(transformer_weight=float(weight), october_ap={str(k): v for k, v in trials.items()}),
                   normal_aircraft_link=dict(share=float(normal.mean()), ap=float(average_precision_score(yt[normal], p[normal])),
                                             **confusion(yt[normal], p[normal] >= cut)),
                   xgboost_settings=dict(used=Settings.params, rounds=Settings.rounds, october_ap_default=default_ap, october_ap_tuned=tuned_ap),
                   training_rows=len(data.fit), test_rows=len(yt),
                   status="exploratory: November-December was examined before this work")
    (FINAL / "comparison.json").write_text(json.dumps(summary, indent=2))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
