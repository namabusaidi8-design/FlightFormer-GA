"""Does FlightFormer-GA add anything once the two-hour features are available?

Every classifier is trained on the same July-September rows with the same settings.
Class weight, features and thresholds are chosen without November-December.
Fits are cached in data/two_hour, so an interrupted run can be continued.
"""
import argparse
import json
import os
import threading
from time import perf_counter, sleep

import numpy as np
import psutil
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src.improve import LAG, NOVEMBER_FIRST, OCTOBER_FIRST
from src.improve_ga import random_like
from src.optimization.search import evolve
from src.two_hour_hybrid import DIM, OUT, TOKENS, WORK

SEEDS = (42, 43, 44)
MISSING = -9999.
RANDOM = [f"random_{i}" for i in range(1, 6)]


class Data:
    def __init__(self):
        meta = np.load(WORK / "meta.npz")
        later = np.flatnonzero(meta["month"] >= 7)
        self.y, self.month, self.day = (meta[k][later] for k in ("y", "month", "day"))
        self.columns = json.loads((WORK / "schema.json").read_text())["columns"]
        self.x = np.load(WORK / "tabular.npy", mmap_mode="r")[later[0]:later[-1] + 1]
        with np.load(WORK / "embeddings.npz") as saved:
            if not np.array_equal(saved["id"], meta["id"][later]):
                raise ValueError("Embedding ID mismatch")
            self.transformer = saved["p"]
            if not (WORK / "z.npy").exists():
                np.save(WORK / "z.npy", saved["z"])
        self.z = np.load(WORK / "z.npy", mmap_mode="r")
        self.fit = np.flatnonzero(self.day <= OCTOBER_FIRST - LAG)
        self.october = np.flatnonzero((self.month == 10) & (self.day <= NOVEMBER_FIRST - LAG))
        self.test = np.flatnonzero(self.month >= 11)
        n = len(self.columns)
        # One gene per table column and one per 16-number embedding.
        self.genes = [(c, [i]) for i, c in enumerate(self.columns)]
        self.genes += [(f"T:{t}", list(range(n + i * DIM, n + (i + 1) * DIM))) for i, t in enumerate(TOKENS)]
        self.sizes = [n, len(TOKENS)]

    def cols(self, mask):
        return np.array([c for bit, (_, cs) in zip(mask, self.genes) if bit for c in cs])

    def rows(self, index, cols):
        n = len(self.columns)
        # A fixed value for "missing" keeps XGBoost's compact dense storage.
        table = np.nan_to_num(self.x[index][:, cols[cols < n]], nan=MISSING)
        return np.concatenate([table, self.z[index][:, cols[cols >= n] - n].astype(np.float32)], axis=1)


class Feed(xgb.DataIter):
    def __init__(self, data, index, cols, size=100_000):
        self.args, self.size, self.pos = (data, index, cols), size, 0
        super().__init__()

    def reset(self):
        self.pos = 0

    def next(self, input_data):
        data, index, cols = self.args
        if self.pos >= len(index):
            return False
        part = index[self.pos:self.pos + self.size]
        self.pos += self.size
        input_data(data=data.rows(part, cols), label=data.y[part])
        return True


def boost(data, index, cols, power, rounds, seed, **changes):
    y = data.y[index]
    ratio = float((len(y) - y.sum()) / y.sum())
    params = dict(objective="binary:logistic", max_depth=8, eta=.08, min_child_weight=20, reg_lambda=5,
                  subsample=.8, colsample_bytree=.8, scale_pos_weight=ratio ** power, seed=seed,
                  nthread=os.cpu_count())
    return xgb.train(dict(params, **changes), xgb.QuantileDMatrix(Feed(data, index, cols)), rounds)


def predict(data, model, index, cols):
    return np.concatenate([model.inplace_predict(data.rows(index[i:i + 200_000], cols))
                           for i in range(0, len(index), 200_000)])


def curve(y, p):
    order = np.argsort(-p, kind="stable")
    ranked, tp = p[order], np.cumsum(y[order], dtype=np.int64)
    last = np.flatnonzero(np.append(ranked[1:] != ranked[:-1], True))
    return ranked[last], tp[last] / (last + 1), tp[last] / tp[-1]


def thresholds(y, p):
    cut, precision, recall = curve(y, p)
    score = lambda b: (1 + b * b) * precision * recall / np.maximum(b * b * precision + recall, 1e-12)
    return dict(best_f1=float(cut[score(1).argmax()]), recall_focused_f2=float(cut[score(2).argmax()]),
                recall_70=float(cut[np.flatnonzero(recall >= .7)[0]]))


def best_f1(y, p):
    _, precision, recall = curve(y, p)
    return float((2 * precision * recall / np.maximum(precision + recall, 1e-12)).max())


def confusion(y, flag):
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int(y.sum()) - tp, int((y == 0).sum()) - fp
    precision, recall = tp / max(tp + fp, 1), tp / (tp + fn)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=precision, recall=recall,
                f1=2 * precision * recall / max(precision + recall, 1e-12), accuracy=(tp + tn) / len(y))


class Memory:
    """Highest process memory while a block runs."""

    def __enter__(self):
        self.peak, self.on = 0, True

        def watch():
            while self.on:
                self.peak = max(self.peak, psutil.Process().memory_info().rss / 2**20)
                sleep(.2)
        self.thread = threading.Thread(target=watch)
        self.start = psutil.Process().memory_info().rss / 2**20
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.on = False
        self.thread.join()
        self.added = self.peak - self.start


def fit_once(data, name, mask, power, seed, args, index=None):
    path = WORK / f"fit_{name}_{seed}.npz"
    if not path.exists():
        cols, stored = data.cols(mask), WORK / f"fit_{name}_{seed}.ubj"
        with Memory() as memory:
            started = perf_counter()
            if stored.exists():  # a published model: predict only
                model = xgb.Booster(model_file=stored)
            else:
                model = boost(data, data.fit if index is None else index, cols, power, args.rounds, seed,
                              **getattr(args, "params", {}))
                model.save_model(stored)
            seconds = perf_counter() - started
        np.savez(path, october=predict(data, model, data.october, cols),
                 test=predict(data, model, data.test, cols), seconds=seconds, added_mb=memory.added)
        saved = np.load(path)
        print(f"{name:16s} seed={seed} columns={len(cols):4d} {seconds:6.0f}s "
              f"October AP={average_precision_score(data.y[data.october], saved['october']):.4f}", flush=True)
    return dict(np.load(path))


def search(data, power, args, path=OUT / "ga_search.json"):
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(42)
    windows = []
    for months, scored, first in (((7,), 8, 213), ((7, 8), 9, 244)):
        fit = np.flatnonzero(np.isin(data.month, months) & (data.day <= first - LAG))
        score = np.flatnonzero(data.month == scored)
        windows.append((np.sort(rng.choice(fit, args.ga_rows, replace=False)),
                        np.sort(rng.choice(score, args.ga_rows // 2, replace=False))))
    total = data.cols([1] * len(data.genes)).size

    def evaluate(indices):
        cols = data.cols([int(i in set(indices)) for i in range(len(data.genes))])
        out = []
        for fit, score in windows:
            p = predict(data, boost(data, fit, cols, power, args.ga_rounds, 42, eta=.15, max_depth=6),
                        score, cols)
            out.append((average_precision_score(data.y[score], p) + best_f1(data.y[score], p)) / 2)
        return float(np.mean(out)) - .002 * len(cols) / total

    started = perf_counter()
    found = evolve(len(data.genes), dict(population=args.population, generations=args.generations, tournament=3,
                   crossover=.8, mutation=.03, elite=2, penalty=0.), 42, evaluate)
    mask = [int(i in set(found["indices"])) for i in range(len(data.genes))]
    result = dict(mask=mask, seconds=perf_counter() - started, evaluations=found["evaluations"],
                  history=[dict(generation=g["generation"], fitness=g["fitness"]) for g in found["generations"]],
                  selected=[n for bit, (n, _) in zip(mask, data.genes) if bit],
                  fitness="mean of AP and best F1 over August and September, minus 0.002 x share of columns kept")
    path.write_text(json.dumps(result, indent=2))
    return result


def bootstrap(y, day, pairs, decisions, repeats):
    """Paired resampling of whole days for AP and F1 differences."""
    _, code = np.unique(day, return_inverse=True)
    days = code.max() + 1
    prepared = {}
    for name, p in decisions.items():
        order = np.argsort(-p[0], kind="stable")
        flag = p[0] >= p[1]
        prepared[name] = (code[order], y[order], np.bincount(code, flag & (y == 1), days), np.bincount(code, flag, days))
    positives = np.bincount(code, y, days)
    rng, draws = np.random.default_rng(42), {pair: [] for pair in pairs}
    for _ in range(repeats):
        w = np.bincount(rng.integers(0, days, days), minlength=days).astype(np.float64)
        value = {}
        for name, (c, t, tp, flagged) in prepared.items():
            weight = w[c]
            hit = np.cumsum(weight * t)
            ap = float((hit / np.maximum(np.cumsum(weight), 1e-12) * weight * t).sum() / hit[-1])
            value[name] = np.array([ap, 2 * (w @ tp) / (w @ flagged + w @ positives)])
        for a, group in pairs:
            draws[a, group].append(value[a] - np.mean([value[g] for g in group], axis=0))
    out = {}
    for (a, group), d in draws.items():
        low, high = np.percentile(d, [2.5, 97.5], axis=0)
        label = f"{a} - {'random mean' if len(group) > 1 else group[0]}"
        out[label] = dict(ap_95ci=[low[0], high[0]], f1_95ci=[low[1], high[1]])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--ga-rows", type=int, default=100_000)
    parser.add_argument("--ga-rounds", type=int, default=60)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data()
    n = len(data.columns)
    table = [1] * n + [0] * len(TOKENS)
    yo, yt = data.y[data.october], data.y[data.test]

    # Class weighting, chosen on October by F1 with the table-only model, then used everywhere.
    weights = {}
    for label, power in (("full", 1.), ("square_root", .5), ("none", 0.)):
        saved = fit_once(data, f"weight_{label}", table, power, 42, args)
        weights[label] = dict(power=power, october_f1=best_f1(yo, saved["october"]),
                              october_ap=float(average_precision_score(yo, saved["october"])))
    chosen = max(weights, key=lambda k: weights[k]["october_f1"])
    power = weights[chosen]["power"]
    print("Class weight:", chosen, weights, flush=True)

    masks = {"xgboost": table, "hybrid": [1] * len(data.genes)}
    ga = search(data, power, args)
    masks["hybrid_ga"] = ga["mask"]
    rng = np.random.default_rng(42)
    masks.update({name: random_like(rng, ga["mask"], data.sizes) for name in RANDOM})
    fits = {}
    for name, mask in masks.items():
        for seed in SEEDS if name not in RANDOM else (42,):
            fits[name, seed] = fit_once(data, name, mask, power, seed, args)
    fits["transformer", 42] = dict(october=data.transformer[data.october], test=data.transformer[data.test],
                                   seconds=np.nan, added_mb=np.nan)

    results = {}
    for (name, seed), saved in fits.items():
        cuts = thresholds(yo, saved["october"])
        results.setdefault(name, {})[str(seed)] = dict(
            columns=int(data.cols(masks[name]).size) if name in masks else None,
            fit_seconds=float(saved["seconds"]) if name in masks else None,
            october_ap=float(average_precision_score(yo, saved["october"])),
            october_f1=best_f1(yo, saved["october"]),
            test_ap=float(average_precision_score(yt, saved["test"])),
            test_roc_auc=float(roc_auc_score(yt, saved["test"])), thresholds=cuts,
            test={k: confusion(yt, saved["test"] >= t) for k, t in cuts.items()})
    decisions = {k[0]: (v["test"], results[k[0]]["42"]["thresholds"]["best_f1"])
                 for k, v in fits.items() if k[1] == 42}
    pairs = [("hybrid", ("xgboost",)), ("hybrid_ga", ("xgboost",)), ("hybrid_ga", ("hybrid",)),
             ("hybrid_ga", tuple(RANDOM)), ("xgboost", ("transformer",))]
    summary = dict(balance=dict(july_september=float(data.y[data.fit].mean()), october=float(yo.mean()),
                                november_december=float(yt.mean())),
                   class_weight=dict(chosen=chosen, trials=weights), results=results,
                   differences=bootstrap(yt, data.day[data.test], pairs, decisions, args.bootstrap),
                   training_rows=len(data.fit), test_rows=len(yt), settings=vars(args),
                   status="exploratory: November-December was examined before this work")
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2))

    # Scalability and feature contributions, October only.
    scale, rng = [], np.random.default_rng(42)
    for rows in (100_000, 400_000):
        index = np.sort(rng.choice(data.fit, min(rows, len(data.fit)), replace=False))
        for name in ("xgboost", "hybrid", "hybrid_ga"):
            saved = fit_once(data, f"scale{rows}_{name}", masks[name], power, 42, args, index)
            scale.append(dict(model=name, rows=len(index), seconds=float(saved["seconds"]),
                              october_ap=float(average_precision_score(yo, saved["october"]))))
    for name in ("xgboost", "hybrid", "hybrid_ga"):
        r = results[name]["42"]
        scale.append(dict(model=name, rows=len(data.fit), seconds=r["fit_seconds"], october_ap=r["october_ap"]))
    cols = data.cols(masks["hybrid_ga"])
    sample = np.sort(rng.choice(data.october, min(10_000, len(data.october)), replace=False))
    model = xgb.Booster(model_file=WORK / "fit_hybrid_ga_42.ubj")
    shap = model.predict(xgb.DMatrix(data.rows(sample, cols)), pred_contribs=True)[:, :-1]
    owner = [g for bit, (g, cs) in zip(masks["hybrid_ga"], data.genes) if bit for _ in cs]
    importance = {g: float(np.abs(shap[:, [i for i, o in enumerate(owner) if o == g]].sum(axis=1)).mean()) for g in dict.fromkeys(owner)}
    (OUT / "scale_shap.json").write_text(json.dumps(dict(
        scalability=scale, shap=dict(sorted(importance.items(), key=lambda kv: -kv[1]))), indent=2))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
