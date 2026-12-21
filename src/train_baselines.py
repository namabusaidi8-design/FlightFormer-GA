"""Phase 3 validation stage. No reads of test labels here."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from src.data.pipeline import load_config
from src.evaluation.harness import infer, peak_mb, predictions, select
from src.features.schedule import digest, inputs
from src.models.baselines import Baseline, encode, fit_encoder

CONFIG = Path("configs/baselines.yaml")
ROOT = Path("data/phase3")
LOG = Path("results/metrics/phase3")
PRED = Path("results/predictions/phase3")


def context():
    cfg = load_config(CONFIG)
    _, paths = inputs()
    manifest = json.loads(Path(cfg["features"]).read_text())
    path = manifest["path"]
    if digest(path) != cfg["feature_sha256"] or manifest["sha256"] != cfg["feature_sha256"]:
        raise ValueError("Unrecognized feature table")
    source = pq.ParquetFile(path)
    if source.num_row_groups != 12:
        raise ValueError("Monthly row groups changed")
    return cfg, source, paths


def months(source, start, end):
    for month in range(start, end + 1):
        frame = pl.from_arrow(source.read_row_group(month-1))
        label = ("train_transformer" if month <= 6 else "ga_fit" if month <= 8 else
                 "ga_score" if month == 9 else "validation" if month == 10 else "test")
        if frame["MONTH"].unique().to_list() != [month] or frame["SPLIT"].unique().to_list() != [label]:
            raise ValueError("Invalid cohort")
        yield frame


def training(source, start, limit, seed):
    if start not in (1, 7):
        raise ValueError("Invalid training period")
    n = sum(source.metadata.row_group(i).num_rows for i in range(start-1, 9))
    if limit is None:
        return lambda: months(source, start, 9), n
    idx = np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))
    pieces, offset = [], 0
    for frame in months(source, start, 9):
        local = idx[(idx >= offset) & (idx < offset+frame.height)] - offset
        pieces.append(frame[local])
        offset += frame.height
    sample = pl.concat(pieces)
    return lambda: iter([sample]), limit


def save(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path)


def train(name, window):
    cfg, source, _ = context()
    start = cfg["windows"][window]
    key = f"{name}_{window}"
    folder = ROOT / key
    for p in [LOG, folder, PRED]:
        p.mkdir(parents=True, exist_ok=True)
    record = LOG / f"{key}.json"
    if record.exists() or (LOG / "frozen.json").exists():
        raise FileExistsError(f"Selection already recorded for {key}")
    started = time.perf_counter()
    frames, n = training(source, start, cfg["trial_rows"], cfg["seed"])
    encoder = fit_encoder(frames)
    x, y = encode(frames, encoder, folder / "trial.npy", n)
    trials = []
    for i, params in enumerate(cfg["models"][name]):
        ts = time.perf_counter()
        adapter = Baseline(name, encoder).fit(x, y, params, cfg)
        fit_time = time.perf_counter() - ts
        meta, scores, seconds = infer(adapter, months(source, 10, 10), cfg)
        choice = select(meta, scores)
        output = PRED / f"{key}_trial{i}.parquet"
        predictions(meta, scores, choice).write_parquet(output)
        trials.append(dict(params=params, train_rows=n, fit_seconds=fit_time, inference_seconds=seconds,
                           path=str(output), **asdict(choice)))
        print(key, "trial", i, choice, flush=True)
    best = max(trials, key=lambda row: row["validation_ap"])
    del x, y, adapter, frames
    tune_time = time.perf_counter() - started
    ts = time.perf_counter()
    frames, n = training(source, start, cfg["forest_rows"] if name == "forest" else None, cfg["seed"])
    encoder = fit_encoder(frames)
    x, y = encode(frames, encoder, folder / "training.npy", n)
    prep = time.perf_counter() - ts
    ts = time.perf_counter()
    adapter = Baseline(name, encoder).fit(x, y, best["params"], cfg)
    fit_time = time.perf_counter() - ts
    meta, scores, seconds = infer(adapter, months(source, 10, 10), cfg)
    decision = select(meta, scores)
    validation = PRED / f"{key}_validation.parquet"
    predictions(meta, scores, decision).write_parquet(validation)
    checkpoint = folder / "model.joblib"
    joblib.dump(adapter, checkpoint)
    save(record, dict(key=key, name=name, window=window, train_rows=n,
        period=f"2015-{start:02d} to 2015-09", seed=cfg["seed"], config_sha256=digest(CONFIG),
        feature_sha256=cfg["feature_sha256"], trials=trials, selection="October AP",
        params=best["params"], negative_positive_ratio=adapter.ratio,
        tuning_seconds=tune_time, preprocessing_seconds=prep, fit_seconds=fit_time,
        validation_seconds=seconds, peak_mb=peak_mb(), validation=str(validation),
        validation_sha256=digest(validation), checkpoint=str(checkpoint),
        checkpoint_sha256=digest(checkpoint), decision=asdict(decision)))
    print(key, "selected", decision, fit_time, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
