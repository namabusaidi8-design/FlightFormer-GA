"""Phase 5. Reuse Phase 3 partitions, XGBoost settings and evaluation."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
import polars as pl
import xgboost as xgb

from src.data.pipeline import load_config
from src.evaluate_baseline import validate_saved
from src.evaluation.harness import Decision, infer, metrics, peak_mb, predictions, select
from src.features.pipeline import FEATURES, NUMERIC
from src.features.schedule import digest
from src.models.baselines import Batches, fit_encoder
from src.run_smoke import append_metrics
from src.train_baselines import context, months, save

CONFIG = Path("configs/hybrid.yaml")
ROOT = Path("data/phase5")
LOG = Path("results/metrics/phase5")
PRED = Path("results/predictions/phase5")
FIG = Path("results/figures/phase5")
RUNS = Path("results/metrics/runs.csv")
META = ["FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED", "SPLIT"]


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def aligned(array, ids):
    if not np.array_equal(array, ids):
        raise ValueError("Embedding ID mismatch")


def check_indices(indices, width):
    if (not indices or sorted(set(indices)) != indices or indices[0] < 0
            or indices[-1] >= width):
        raise ValueError("Invalid feature mask")


class Dataset:
    def __init__(self):
        self.cfg = load_config(CONFIG)
        self.base, self.source, self.paths = context()
        self.matched = load(self.cfg["matched"])
        self.manifest = load(self.cfg["manifest"])
        if (self.manifest["checkpoint_sha256"] != self.cfg["checkpoint_sha256"]
                or self.manifest["numeric"] != [c for c in NUMERIC if c != "DAY_OF_YEAR"]
                or self.manifest["contextual_width"] != 144
                or self.matched["feature_sha256"] != self.base["feature_sha256"]
                or self.cfg["seed"] != self.matched["seed"]):
            raise ValueError("Changed phase inputs")
        self.names = [f"embedding_{i}" for i in range(144)] + self.manifest["numeric"]
        for path in (ROOT, LOG, FIG, PRED):
            path.mkdir(parents=True, exist_ok=True)

    def frame(self, month, original=False):
        frame = next(months(self.source, month, month))
        if original:
            return frame
        entry = self.manifest["files"][month-7]
        if month != entry["month"] or digest(entry["path"]) != entry["sha256"]:
            raise ValueError("Invalid embedding artifact")
        with np.load(entry["path"], allow_pickle=False) as data:
            aligned(data["FLIGHT_ID"], frame["FLIGHT_ID"].to_numpy())
            z, numeric = data["contextual"], data["numeric"]
        if (z.shape != (len(frame), 144) or numeric.shape != (len(frame), 30)
                or z.dtype != np.float16 or numeric.dtype != np.float32):
            raise ValueError("Invalid embedding shape or precision")
        return frame.select(META), z, numeric

    def matrix(self, month, indices, encoder=None):
        if encoder is not None:
            frame = self.frame(month, True)
            x = encoder.transform(frame.select(FEATURES))[:, indices]
            return frame.select(META), np.ascontiguousarray(x)
        meta, z, numeric = self.frame(month)
        x = np.empty((len(meta), len(indices)), dtype=np.float32)
        for i in range(0, len(meta), self.base["batch"]):
            sl = slice(i, i+self.base["batch"])
            x[sl] = np.concatenate((z[sl], numeric[sl]), axis=1)[:, indices]
        return meta, x


def fit(ds, key, indices):
    start = time.perf_counter()
    encoder = None
    if key == "M6":
        encoder = fit_encoder(lambda: months(ds.source, 7, 9))
        joblib.dump(encoder, ROOT/"M6_encoder.joblib")
    x = np.lib.format.open_memmap(ROOT/"fit.npy", mode="w+", dtype="float32",
                                  shape=(1484267, len(indices)))
    y = np.empty(len(x), dtype=np.int32)
    offset = 0
    for m in (7, 8, 9):
        frame, values = ds.matrix(m, indices, encoder)
        end = offset + len(frame)
        x[offset:end] = values
        y[offset:end] = frame["IS_DELAYED"].to_numpy()
        offset = end
        del values
    ratio = float((len(y)-y.sum()) / y.sum())
    if offset != len(y) or ratio != ds.matched["negative_positive_ratio"]:
        raise ValueError("Training cohort differs")
    x.flush()
    prep = time.perf_counter()-start
    options = dict(ds.matched["params"])
    rounds = options.pop("rounds")
    threads = ds.base["threads"]
    start = time.perf_counter()
    train = xgb.QuantileDMatrix(Batches(x, y, ds.base["batch"]), nthread=threads)
    booster = xgb.train(dict(options, objective="binary:logistic", seed=ds.cfg["seed"],
                             nthread=threads, scale_pos_weight=ratio), train, num_boost_round=rounds)
    duration = time.perf_counter()-start
    booster.save_model(ROOT/f"{key}.ubj")
    return booster, encoder, prep, duration


def score(ds, booster, encoder, indices, periods):
    class Adapter:
        def predict(self, frame, cfg):
            return booster.inplace_predict(self.x)
    adapter = Adapter()

    def frames():
        for month in periods:
            frame, adapter.x = ds.matrix(month, indices, encoder)
            yield frame
            adapter.x = None
    return infer(adapter, frames(), ds.cfg)


def final(ds, key, indices):
    names = FEATURES if key == "M6" else ds.names
    check_indices(indices, len(names))
    path = PRED/f"{key}_test.parquet"
    record = LOG/f"{key}.json"
    lock = LOG/f"{key}_october.json"
    model_path = ROOT/f"{key}.ubj"
    if path.exists() or record.exists():
        raise FileExistsError(f"Already evaluated {key}")
    if not lock.exists():
        model, encoder, prep, seconds = fit(ds, key, indices)
        meta, prob, _ = score(ds, model, encoder, indices, [10])
        decision = select(meta, prob)
        val = PRED/f"{key}_validation.parquet"
        predictions(meta, prob, decision).write_parquet(val)
        save(lock, dict(decision=asdict(decision), indices=indices,
                        features=[names[i] for i in indices], params=ds.matched["params"],
                        config_sha256=digest(CONFIG), checkpoint=digest(model_path),
                        encoder=digest(ROOT/"M6_encoder.joblib") if encoder else None,
                        preprocessing_seconds=prep, fit_seconds=seconds,
                        validation_sha256=digest(val), train_peak_mb=peak_mb()))
        print(key, "October decision frozen", decision, flush=True)
    frozen = load(lock)
    if (indices != frozen["indices"] or digest(CONFIG) != frozen["config_sha256"]
            or digest(model_path) != frozen["checkpoint"]):
        raise ValueError("Frozen inputs changed")
    model = xgb.Booster()
    model.load_model(model_path)
    model.set_param({"nthread": ds.base["threads"]})
    encoder = None
    if key == "M6":
        if digest(ROOT/"M6_encoder.joblib") != frozen["encoder"]:
            raise ValueError("M6 encoder changed")
        encoder = joblib.load(ROOT/"M6_encoder.joblib")
    decision = Decision(**frozen["decision"])
    start = time.perf_counter()
    meta, prob, inference = score(ds, model, encoder, indices, [11, 12])
    pipeline_time = time.perf_counter()-start
    result = predictions(meta, prob, decision)
    ids = pl.read_parquet(ds.paths["split_file"]).filter(pl.col("SPLIT")=="test")["FLIGHT_ID"]
    validate_saved(result, ids, decision)
    tmp = path.with_suffix(".tmp")
    result.write_parquet(tmp)
    if not result.equals(pl.read_parquet(tmp)):
        raise ValueError("Prediction read-back mismatch")
    row = dict(model=key, seed=ds.cfg["seed"], config_file=str(CONFIG), config_sha256=digest(CONFIG),
               run_id=key+"_"+digest(lock)[:12], feature_sha256=ds.base["feature_sha256"],
               data_size=1484267, train_period="2015-07/09", validation_period="2015-10",
               score_period="2015-11/12", score_rows=len(result), selected_features=len(indices),
               preprocessing_seconds=frozen["preprocessing_seconds"], train_time_seconds=frozen["fit_seconds"],
               inference_seconds=inference, predictions_per_second=len(result)/inference,
               inference_with_io_seconds=pipeline_time, peak_ram_mb=max(frozen["train_peak_mb"], peak_mb()),
               device="CPU", predictions_path=path.as_posix(), predictions_sha256=digest(tmp),
               platform=platform.platform(), xgboost=xgb.__version__, **asdict(decision), **metrics(result))
    tmp.replace(path)
    save(record, row)
    report_one(key)
    print(key, row["AP"], row["F1"], flush=True)


def report_one(key):
    from src.report_baselines import plots
    row = load(LOG/f"{key}.json")
    path = row["predictions_path"]
    if digest(path) != row["predictions_sha256"]:
        raise ValueError("Prediction checksum mismatch")
    result = pl.read_parquet(path)
    if any(not np.isclose(row[k], v, rtol=0, atol=1e-12) for k, v in metrics(result).items()):
        raise ValueError("Metric mismatch")
    plots("xgboost_"+key, result, row, FIG)
    with RUNS.open(newline="") as f:
        seen = {r["run_id"] for r in csv.DictReader(f)}
    if row["run_id"] not in seen:
        append_metrics(RUNS, row)


if __name__ == "__main__":
    ds = Dataset()
    if sys.argv[1] == "M5":
        final(ds, "M5", list(range(len(ds.names))))
    else:
        key = sys.argv[1]
        plan = load(LOG/"masks.json")
        if plan["config_sha256"] != digest(CONFIG):
            raise ValueError("GA plan changed")
        final(ds, key, plan["masks"][key])
