"""Speed, memory and training size of the new version on two CPU cores.

    python -m src.richer_benchmark predict          # full and Selective Fusion on 10,000, 100,000 and 1,000,000 prepared flights
    python -m src.richer_benchmark size 500000      # trains both models on that many flights; run once per size
"""
import json
import resource
import sys
from time import perf_counter

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src import flightformer2 as ff
from src.evidence import SPLIT, Rule
from src.richer import FOLDER, GROUPS, Richer
from src.richer_ablation import Quarter, sample
from src.richer_final import october
from src.richer_policy import BATCH, strict
from src.richer_transformer import SETTING, RicherSource
from src.two_hour_compare import WORK, Memory, boost, best_f1, predict
from src.two_hour_final import logit

TRIALS = 5


def save(key, value):
    path = FOLDER / "benchmark.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out[key] = value
    path.write_text(json.dumps(out, indent=2))


@torch.inference_mode()
def predict_times():
    """XGBoost scores every flight; the Transformer scores only the routed ones. Reading the prepared inputs is included."""
    started = perf_counter()
    q, saved = Quarter("2016_4"), np.load(WORK / "richer_scores_2016_4.npz")
    booster, data, scaling = xgb.Booster(model_file=WORK / "richer_xgboost_new.ubj"), RicherSource(new=True), np.load(WORK / "richer_new_scores.npz")
    data.low, data.high, data.mean, data.std = (scaling[k] for k in ("low", "high", "mean", "std"))
    data.temporal, model = True, ff.make_model(data, SETTING)
    model.load_state_dict(torch.load(WORK / "richer_new.pt", weights_only=True))
    model.eval()
    data.table, data.live, data.cats, data.sequences, data.more = q.parts[0], q.parts[1], np.load(q.folder / "tokens.npy", mmap_mode="r"), q.parts[2:4], q.parts[4:6]
    loading = perf_counter() - started
    dev, y = october()
    early = Richer().day[Richer().october] < SPLIT
    rule, batch = Rule(dev["new_xgboost"][early], dev["new_transformer"][early], y[early], "bands"), np.load("data/unseen_final/cut.npy") // BATCH

    def run(index, budget):
        s = logit(np.concatenate([booster.inplace_predict(q.table(index[i:i + 100_000])) for i in range(0, len(index), 100_000)])).astype(float)
        k = np.flatnonzero(strict(-rule.rank(s), batch[index], budget))
        if len(k):
            s[k] = (s[k] + ff.score(model, data, index[k])[:, 0]) / 2
        return s, k
    rng, out = np.random.default_rng(42), dict(loading_seconds=loading, trials=TRIALS)
    for size in (10_000, 100_000, 1_000_000):
        index, times = np.sort(rng.choice(q.n, size, replace=False)), {b: [] for b in (0, 50, 100)}
        started = perf_counter()
        run(index, 100)
        first, trials = perf_counter() - started, TRIALS if size < 1_000_000 else 3
        for trial in range(trials):
            for b in (list(times) if trial % 2 == 0 else list(times)[::-1]):
                started = perf_counter()
                run(index, b)
                times[b].append(perf_counter() - started)
        row = dict(first_run=first)
        for b, v in times.items():
            with Memory() as memory:
                s, k = run(index, b)
            want = saved["new_xgboost"][index].astype(float)
            want[k] = (want[k] + saved["new_transformer"][index][k]) / 2
            assert np.abs(s - want).max() < 1e-3 and len(k) == size * b // 100
            row[b] = dict(seconds=v, median=float(np.median(v)), flights_per_second=float(size / np.median(v)), routed=len(k), peak_mib=memory.peak)
            print(size, b, round(row[b]["median"], 2), "s", round(row[b]["flights_per_second"]), "per second", round(memory.peak), "MiB", flush=True)
        out[size] = row
    small = []  # a live batch: 200 flights at a time
    for _ in range(200):
        index = np.sort(rng.choice(q.n, 200, replace=False))
        started = perf_counter()
        run(index, 100)
        small.append(perf_counter() - started)
    out["batch_of_200"] = dict(p50_ms=1000 * float(np.median(small)), p95_ms=1000 * float(np.quantile(small, .95)))
    out["model_mb"] = sum((WORK / f).stat().st_size for f in ("richer_new.pt", "richer_xgboost_new.ubj")) / 1e6
    save("predict", out)
    print(out["batch_of_200"], out["model_mb"], "loading", loading, "PREDICT DONE", flush=True)


def size(count):
    """Both models on a random part of the training flights, scored on October 2015. Peak memory is of the whole process."""
    choice, peak = json.loads((FOLDER / "choice.json").read_text())["xgboost"], lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    data = RicherSource(new=True)
    rows = sample(data, count)
    model, t_seconds = ff.fit(data, rows, SETTING, 2, 2048, 42, str(count))
    trees = Richer(tuple(GROUPS))
    held = trees.october
    t, t_peak, cols = ff.score(model, data, held)[:, 0], peak(), np.arange(len(trees.columns))
    del model, data
    started = perf_counter()
    booster = boost(trees, rows, cols, 0., choice["rounds"], 42, eta=choice["eta"])
    x_seconds = perf_counter() - started
    x, y = logit(predict(trees, booster, held, cols)), trees.y[held]
    row = dict(flights=len(rows), transformer_seconds=t_seconds, xgboost_seconds=x_seconds, transformer_peak_mib=t_peak, peak_mib=peak(), **{f"{k}_{m}": float(f(y, s)) for k, s in (("xgboost", x), ("transformer", t), ("fusion", (x + t) / 2)) for m, f in (("ap", average_precision_score), ("f1", best_f1))})
    save(f"size_{len(rows)}", row)
    print(row, "SIZE DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    predict_times() if sys.argv[1] == "predict" else size(int(sys.argv[2]))
