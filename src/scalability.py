"""Reproducible downstream scaling with frozen representations and locked decisions."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import polars as pl
import psutil
import xgboost as xgb

from src.data.pipeline import load_config
from src.evaluate_baseline import validate_saved
from src.evaluation.harness import Decision, metrics, peak_mb, predictions, select
from src.features.pipeline import FEATURES
from src.features.schedule import digest
from src.hybrid import Dataset, load
from src.models.baselines import Batches, fit_encoder
from src.train_baselines import save

CONFIG = Path("configs/scalability.yaml")
LOG = Path("results/metrics/phase6")
ROOT = Path("data/phase6")
PRED = Path("results/predictions/phase6")
TOTAL = 1484267
EXTENDED = 4310944
SPLIT = 1021396
COLS = ["FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED", "SPLIT"]


def checksum(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def design(cfg):
    for model in cfg["models"]:
        for size in cfg["sizes"]:
            n = (EXTENDED if model == "extended" else TOTAL) if size == "full" else size
            for seed in cfg["seeds"]:
                yield model, n, seed


def sample_order(extended, seed):
    rng = np.random.default_rng(seed)
    if extended:
        return rng.permutation(EXTENDED)
    # The frozen GA was fit and scored on these exact source positions.
    early = rng.choice(SPLIT, 80000, replace=False)
    late = rng.choice(TOTAL-SPLIT, 20000, replace=False) + SPLIT
    first = np.concatenate([early, late])
    available = np.ones(TOTAL, dtype=bool)
    available[first] = False
    return np.concatenate([first, rng.permutation(np.flatnonzero(available))])


def check_design(cfg, ds):
    ga = load("results/metrics/phase5/M8_search.json")
    if (ds.base["feature_sha256"] != cfg["features_sha256"] or
            ds.base["batch"] != cfg["batch"] or ds.base["threads"] != cfg["threads"]):
        raise ValueError("Phase 3 settings changed")
    if ga["indices"] != load("results/metrics/phase5/masks.json")["masks"]["M8"]:
        raise ValueError("Mask changed")
    splits = pl.read_parquet(ds.paths["split_file"])
    cohorts = {}
    for extended in [False, True]:
        ids = splits.filter(pl.col("SPLIT").is_in(
            ["train_transformer", "ga_fit", "ga_score"] if extended else ["ga_fit", "ga_score"]
        ))["FLIGHT_ID"].to_numpy()
        order = sample_order(extended, cfg["sampling_seed"])
        if len(ids) != len(order) or not np.array_equal(np.sort(order), np.arange(len(ids))):
            raise ValueError("Invalid permutation")
        if not extended:
            first = np.sort(order[:100000])
            if [checksum(ids[first[:80000]]), checksum(ids[first[80000:]])] != ga["sample_sha256"]:
                raise ValueError("GA rows missing from smallest downstream cohort")
        for size in cfg["sizes"]:
            n = len(order) if size=="full" else size
            cohorts[f"{int(extended)}_{n}"] = checksum(ids[np.sort(order[:n])])
    return cohorts


def data(ds, model, n, cfg):
    extended = model == "extended"
    selected = np.sort(sample_order(extended, cfg["sampling_seed"])[:n])
    pieces = {}
    offset = 0
    for m in range(1 if extended else 7, 10):
        end = offset + ds.source.metadata.row_group(m-1).num_rows
        pieces[m] = selected[(selected >= offset) & (selected < end)] - offset
        offset = end
    def frames():
        for m, idx in pieces.items():
            yield ds.frame(m, True)[idx]
    if model in ("M5", "M8"):
        indices = (list(range(174)) if model=="M5"
                   else load("results/metrics/phase5/M8_search.json")["indices"])
        encoder = None
    else:
        indices = list(range(len(FEATURES)))
        encoder = fit_encoder(frames)
    return pieces, encoder, indices


def make_training(ds, model, n, cfg, expected, path):
    pieces, encoder, indices = data(ds, model, n, cfg)
    x = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(n, len(indices)))
    y = np.empty(n, dtype=np.int32)
    ids = np.empty(n, dtype=np.uint32)
    offset = 0
    for month, idx in pieces.items():
        if encoder is not None:
            raw = ds.frame(month, True)[idx]
            meta, values = raw.select(COLS), encoder.transform(raw.select(FEATURES))
        else:
            meta, z, nums = ds.frame(month)
            meta = meta[idx]
        sl = slice(offset, offset+len(idx))
        if encoder is not None:
            x[sl] = values
        else:
            for i in range(0, len(idx), cfg["batch"]):
                ix = idx[i:i+cfg["batch"]]
                x[offset+i:offset+i+len(ix)] = np.concatenate([z[ix], nums[ix]], axis=1)[:, indices]
            del z, nums
        y[sl] = meta["IS_DELAYED"].to_numpy()
        ids[sl] = meta["FLIGHT_ID"].to_numpy()
        offset += len(idx)
    if offset != n or checksum(ids) != expected:
        raise ValueError("Training rows changed")
    x.flush()
    return x, y, encoder, indices


def predict(ds, booster, encoder, indices, months):
    meta, probs, seconds = [], [], 0.
    for month in months:
        frame, x = ds.matrix(month, indices, encoder)
        start = time.perf_counter()
        p = booster.inplace_predict(x)
        seconds += time.perf_counter()-start
        meta.append(frame)
        probs.append(p)
        del x
    return pl.concat(meta), np.concatenate(probs), seconds


def execute(ds, cfg, key, model, n, seed, cohort):
    # One worker per model and size. No simultaneous fits or shared test decisions.
    start = time.perf_counter()
    x, y, encoder, indices = make_training(ds, model, n, cfg, cohort, ROOT/"scratch.npy")
    prep = time.perf_counter()-start
    params = dict(ds.matched["params"])
    rounds = params.pop("rounds")
    ratio = float((n-y.sum())/y.sum())
    params.update(seed=seed, scale_pos_weight=ratio, nthread=cfg["threads"], objective="binary:logistic")
    start = time.perf_counter()
    train = xgb.QuantileDMatrix(Batches(x, y, cfg["batch"]), nthread=cfg["threads"])
    booster = xgb.train(params, train, num_boost_round=rounds)
    fit = time.perf_counter()-start
    del train, x, y
    meta, prob, _ = predict(ds, booster, encoder, indices, [10])
    decision = select(meta, prob)
    locked = ROOT/f"{key}_selection.json"
    save(locked, dict(decision=asdict(decision), params=params, rounds=rounds, indices=indices,
                      training_sha256=cohort, config_sha256=digest(CONFIG)))
    decision = Decision(**load(locked)["decision"])
    meta, prob, duration = predict(ds, booster, encoder, indices, [11, 12])
    result = predictions(meta, prob, decision)
    ids = pl.read_parquet(ds.paths["split_file"]).filter(pl.col("SPLIT")=="test")["FLIGHT_ID"]
    validate_saved(result, ids, decision)
    output = PRED/f"{key}.parquet"
    tmp = output.with_suffix(".tmp")
    result.write_parquet(tmp)
    if not pl.read_parquet(tmp).equals(result):
        raise ValueError("Prediction read-back failed")
    tmp.replace(output)
    return dict(train_time_seconds=fit, preprocessing_seconds=prep, inference_seconds=duration,
                predictions_per_second=len(prob)/duration, peak_ram_mb=peak_mb(),
                predictions_path=output.as_posix(), predictions_sha256=digest(output),
                **asdict(decision), **metrics(result))


def run(model, n, seed):
    cfg = load_config(CONFIG)
    if (model, n, seed) not in list(design(cfg)):
        raise ValueError("Not in registered grid")
    key = f"{model}_{n}_{seed}"
    record = LOG/f"{key}.json"
    if record.exists():
        raise FileExistsError(record)
    ds = Dataset()
    cohort = load(LOG/"design.json")["cohorts"][f"{int(model=='extended')}_{n}"]
    hybrid = model in ("M5","M8")
    ga = load("results/metrics/phase5/M8_search.json")
    tt = load("results/metrics/phase4/m4.json")
    extraction = ds.manifest["total_seconds"] if hybrid else 0.
    transformer = tt["training_seconds"] if hybrid else 0.
    search = ga["seconds"] if model=="M8" else 0.
    columns = (174 if model=="M5" else len(ga["indices"]) if model=="M8" else len(FEATURES))
    reused = seed==42 and n==(EXTENDED if model=="extended" else TOTAL)
    if reused:
        source = (f"results/metrics/phase5/{model}.json" if hybrid else
                  f"results/metrics/phase3/xgboost_{model}_test.json")
        old = load(source)
        if (old["seed"] != seed or old["data_size"] != n or
                old["feature_sha256"] != cfg["features_sha256"] or
                old["predictions_sha256"] != digest(old["predictions_path"])):
            raise ValueError("Reference changed")
        row = {k:old[k] for k in ("train_time_seconds","preprocessing_seconds","inference_seconds",
            "predictions_per_second","peak_ram_mb","predictions_path","predictions_sha256",
            "threshold","validation_ap","validation_f1","AP","F1","ROC_AUC","precision",
            "recall","accuracy","prevalence","TP","FP","TN","FN")}
    else:
        source = "phase6"
        row = execute(ds, cfg, key, model, n, seed, cohort)
    row.update(run_id=key, model=model, data_size=n, seed=seed, training_sha256=cohort,
               source=source, config_sha256=digest(CONFIG), score_rows=934540,
               train_period="Jan-Sep" if model=="extended" else "Jul-Sep",
               validation_period="Oct", score_period="Nov-Dec", selected_features=columns,
               hardware=platform.processor(), ram_bytes=psutil.virtual_memory().total,
               logical_cpus=psutil.cpu_count(), threads=cfg["threads"], xgboost=xgb.__version__,
               platform=platform.platform(), python=platform.python_version(), device="CPU",
               peak_gpu_mb=None, transformer_seconds=transformer, extraction_seconds=extraction,
               search_seconds=search, end_to_end_seconds=transformer+extraction+search+row["train_time_seconds"])
    save(record, row)
    print(key, source, "fit", round(row["train_time_seconds"],2), "AP", round(row["AP"],5), flush=True)


def main():
    for path in [LOG, ROOT, PRED]:
        path.mkdir(exist_ok=True, parents=True)
    cfg = load_config(CONFIG)
    ds = Dataset()
    if ds.matched["params"] != load("results/metrics/phase3/xgboost_extended.json")["params"]:
        raise ValueError("Different baseline settings")
    plan = dict(config_sha256=digest(CONFIG), cohorts=check_design(cfg,ds),
                params=ds.matched["params"], mask_sha256=digest("results/metrics/phase5/masks.json"),
                features=cfg["features_sha256"], test_sha256=digest(ds.paths["split_file"]))
    path = LOG/"design.json"
    if path.exists() and load(path) != plan:
        raise ValueError("Design changed between runs")
    save(path, plan)
    print("Verified nested cohorts", flush=True)
    for model, n, seed in design(cfg):
        key = f"{model}_{n}_{seed}"
        if (LOG/f"{key}.json").exists():
            continue
        if (PRED/f"{key}.parquet").exists():
            raise ValueError("Review orphaned predictions before continuing")
        subprocess.run([sys.executable, "-m", "src.scalability", model, str(n), str(seed)], check=True,
                       env=dict(os.environ, POLARS_MAX_THREADS="4", OPENBLAS_NUM_THREADS="1",
                                OMP_NUM_THREADS=str(cfg["threads"])))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
