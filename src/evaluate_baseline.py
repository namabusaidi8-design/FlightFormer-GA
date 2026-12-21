"""Freeze the complete validation registry, then score each model exactly once."""
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
import platform
import sys

import joblib
import polars as pl

from src.train_baselines import CONFIG, LOG, PRED, context, months, save
from src.features.schedule import digest
from src.evaluation.harness import Decision, infer, metrics, peak_mb, predictions, select

FROZEN = LOG / "frozen.json"
PRIMARY = ("M8 minus July-September XGBoost on test AP. Pair by FLIGHT_ID and resample "
           "whole days at least 1000 times. Two-sided alpha 0.05 and 95% interval.")


def freeze():
    if FROZEN.exists():
        raise FileExistsError("Already frozen")
    cfg, source, _ = context()
    valid = next(months(source, 10, 10)).select("FLIGHT_ID", "MONTH", "IS_DELAYED", "SPLIT")
    records = {}
    for name, window in product(cfg["models"], cfg["windows"]):
        key = f"{name}_{window}"
        row = json.loads((LOG / f"{key}.json").read_text())
        n = cfg["forest_rows"] if name == "forest" else (
            1484267 if window == "matched" else 4310944)
        if (row["key"] != key or row["config_sha256"] != digest(CONFIG)
                or row["feature_sha256"] != cfg["feature_sha256"]
                or row["train_rows"] != n or row["seed"] != cfg["seed"]
                or [t["params"] for t in row["trials"]] != cfg["models"][name]
                or row["params"] != max(row["trials"], key=lambda t: t["validation_ap"])["params"]
                or row["checkpoint_sha256"] != digest(row["checkpoint"])
                or row["validation_sha256"] != digest(row["validation"])):
            raise ValueError(f"Selection mismatch for {key}")
        saved = pl.read_parquet(row["validation"])
        if not saved.select("FLIGHT_ID", "IS_DELAYED").equals(valid.select("FLIGHT_ID", "IS_DELAYED")):
            raise ValueError("Validation IDs differ")
        if asdict(select(valid, saved["probability"])) != row["decision"]:
            raise ValueError("Cannot reproduce October decision")
        records[key] = row
    if len(records) != 6:
        raise ValueError("Expected all six baselines")
    save(FROZEN, dict(primary=PRIMARY, config_sha256=digest(CONFIG), models=records))
    print("Frozen", digest(FROZEN))


def validate_saved(frame, ids, decision):
    if frame.columns != ["FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED", "probability", "prediction"]:
        raise ValueError("Unexpected prediction schema")
    if not frame["FLIGHT_ID"].equals(ids) or ids.n_unique() != len(ids):
        raise ValueError("Test cohort mismatch")
    if set(frame["MONTH"].unique()) != {11, 12}:
        raise ValueError("Test months required")
    if not frame["prediction"].equals((frame["probability"] >= decision.threshold).cast(pl.Int8)):
        raise ValueError("Frozen threshold mismatch")


def evaluate(key):
    cfg, source, paths = context()
    frozen = json.loads(FROZEN.read_text())
    record = frozen["models"][key]
    if (digest(CONFIG) != frozen["config_sha256"]
            or digest(record["checkpoint"]) != record["checkpoint_sha256"]
            or record != json.loads((LOG / f"{key}.json").read_text())):
        raise ValueError("Changed experiment inputs")
    decision = Decision(**record["decision"])
    output = PRED / f"{key}_test.parquet"
    summary = LOG / f"{key}_test.json"
    if summary.exists() or output.exists():
        raise FileExistsError(f"{key} already evaluated")
    ids = pl.read_parquet(paths["split_file"]).filter(pl.col("SPLIT") == "test")["FLIGHT_ID"]
    if len(ids) != 934540:
        raise ValueError("Unexpected test size")
    # Only load local models trained by this project.
    model = joblib.load(record["checkpoint"])
    meta, scores, seconds = infer(model, months(source, 11, 12), cfg)
    frame = predictions(meta, scores, decision)
    validate_saved(frame, ids, decision)
    tmp = output.with_suffix(".tmp")
    frame.write_parquet(tmp)
    saved = pl.read_parquet(tmp)
    if not saved.equals(frame):
        raise ValueError("Prediction read-back failed")
    row = dict(model=key, config_file=str(CONFIG), config_sha256=digest(CONFIG),
               selection_sha256=digest(FROZEN), seed=cfg["seed"], data_size=record["train_rows"],
               train_period=record["period"], validation_period="2015-10", score_period="2015-11/12",
               score_rows=len(scores), threshold=decision.threshold, validation_ap=decision.validation_ap,
               validation_f1=decision.validation_f1, preprocessing_seconds=record["preprocessing_seconds"],
               tuning_seconds=record["tuning_seconds"], train_time_seconds=record["fit_seconds"],
               inference_seconds=seconds, predictions_per_second=len(scores)/seconds,
               peak_ram_mb=max(peak_mb(), record["peak_mb"]), device="CPU", peak_gpu_mb=None,
               feature_sha256=cfg["feature_sha256"], predictions_path=output.as_posix(),
               predictions_sha256=digest(tmp), platform=platform.platform(),
               run_id=f"{digest(FROZEN)[:12]}_{key}", **metrics(saved))
    tmp.replace(output)
    save(summary, row)
    print(key, row["AP"], row["F1"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        evaluate(sys.argv[1])
