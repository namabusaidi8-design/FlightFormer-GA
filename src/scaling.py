"""One measurement per process: training time, inference speed and peak private memory.

    python -m src.scaling MODEL ROWS     MODEL: xgboost, lightgbm, hybrid, hybrid_ga, xgboost_sequence, transformer
"""
import json
import sys
import threading
from time import perf_counter, sleep

import numpy as np

from src.two_hour_final import FINAL, T, Data, Settings


def private_mb():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("RssAnon")) / 1024


def main(kind, rows, raw):
    peak, running = [0.], [True]

    def watch():
        while running:
            peak[0] = max(peak[0], private_mb())
            sleep(.1)

    if kind == "xgboost_sequence":
        from src.sequence_control import SequenceData
        data = SequenceData()
    else:
        data = Data()
    n, rng = data.sizes[0], np.random.default_rng(42)
    fit = data.fit if rows >= len(data.fit) else np.sort(rng.choice(data.fit, rows, replace=False))
    query = np.sort(rng.choice(data.october, 200_000, replace=False))
    if kind == "transformer":
        import torch
        from src import flightformer2 as ff
        torch.set_num_threads(2)
        source = ff.Source(raw)
        setting = json.loads((FINAL.parent / "flightformer2.json").read_text())["setting"]
        threading.Thread(target=watch, daemon=True).start()
        steps = 2 * (len(fit) // 2048)
        # Time per step does not depend on the number of rows, so long runs are extrapolated.
        model, seconds = ff.fit(source, fit, setting, 2, 2048, 42, "scaling", limit=min(steps, 200))
        seconds, estimated = seconds * steps / min(steps, 200), steps > 200
        started = perf_counter()
        ff.score(model, source, query)
    else:
        cols = data.cols(dict(xgboost=[1] * n + [0] * 4, lightgbm=[1] * n + [0] * 4, hybrid=[1] * (n + 4), xgboost_sequence=[1] * len(data.columns),
                              hybrid_ga=json.loads((FINAL / "ga_search.json").read_text())["mask"])[kind])
        estimated = False
        threading.Thread(target=watch, daemon=True).start()
        started = perf_counter()
        if kind == "lightgbm":
            import lightgbm as lgb
            from src.final_ablation import LGB
            x = np.empty((len(fit), len(cols)), dtype=np.float32)
            for i in range(0, len(fit), 200_000):
                x[i:i + 200_000] = data.rows(fit[i:i + 200_000], cols)
            model = lgb.train(dict(LGB, seed=42), lgb.Dataset(x, data.y[fit]), Settings.rounds)
        else:
            from src.two_hour_compare import boost
            model = boost(data, fit, cols, 0., Settings.rounds, 42, **Settings.params)
        seconds = perf_counter() - started
        x = data.rows(query, cols)
        started = perf_counter()
        model.predict(x) if kind == "lightgbm" else model.inplace_predict(x)
    inference = perf_counter() - started
    running.clear()
    print("SCALE " + json.dumps(dict(model=kind, rows=len(fit), train_seconds=seconds, estimated=estimated, inference_seconds_200k=inference, peak_mb=peak[0])), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "data/raw/flights.csv")
