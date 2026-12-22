"""Freeze M4, persist contextual embeddings, select on October and score once."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from src.data.policy import verify_split
from src.evaluation.harness import Decision, infer, metrics, peak_mb, predictions, select
from src.evaluate_baseline import validate_saved
from src.features.schedule import digest
from src.models.tabtransformer import CATS, NUMS, encode
from src.report_baselines import plots
from src.run_smoke import append_metrics
from src.train_transformer import CONFIG, DEVICE, LOG, ROOT, init, restore, write

EMB = Path("data/embeddings")
OUT = Path("results/predictions/phase4")
FIG = Path("results/figures/phase4")
RESULT = LOG / "test.json"
LOCK = LOG / "october.json"
CHECKPOINT = ROOT / "m4.pt"


def load(path):
    return json.loads(path.read_text())


def verify_arrays(ids, z, numeric, expected_ids, width):
    if (not np.array_equal(ids, expected_ids) or z.shape != (len(ids), width)
            or numeric.shape != (len(ids), len(NUMS)) or z.dtype != np.float16
            or numeric.dtype != np.float32):
        raise ValueError("Bad M4 embedding schema or IDs")
    for start in range(0, len(ids), 20000):
        if not (np.isfinite(z[start:start+20000]).all() and
                np.isfinite(numeric[start:start+20000]).all()):
            raise ValueError("Non-finite embeddings")


class Exporter:
    """Use one pass for both full-precision M4 scores and downstream embeddings."""

    def __init__(self, model, state):
        self.model, self.state = model, state

    @torch.inference_mode()
    def predict(self, frame, cfg):
        if self.model.training:
            raise ValueError("Expected a frozen model")
        cats, nums = encode(frame, self.state)
        batch = cfg["batch_size"]
        width = len(CATS) * cfg["architecture"]["dim"]
        self.numeric = nums.numpy()
        self.z = np.empty((len(frame), width), dtype=np.float16)
        probabilities = np.empty(len(frame), dtype=np.float32)
        for start in range(0, len(frame), batch):
            sl = slice(start, start+batch)
            features = self.model.contextual(cats[sl].to(DEVICE))
            logits = self.model.head(torch.cat((features, nums[sl].to(DEVICE)), dim=1))
            probabilities[sl] = logits.sigmoid().flatten().cpu().numpy()
            self.z[sl] = features.cpu().numpy()
        return probabilities


def extract_month(month, frame, model, state, cfg, expected_ids):
    adapter = Exporter(model, state)
    meta, scores, seconds = infer(adapter, [frame], cfg)
    ids = meta["FLIGHT_ID"].to_numpy()
    width = len(CATS)*cfg["architecture"]["dim"]
    verify_arrays(ids, adapter.z, adapter.numeric, expected_ids, width)
    path = EMB / f"m4_2015_{month:02d}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, FLIGHT_ID=ids, contextual=adapter.z, numeric=adapter.numeric)
    # Compare all persisted values to their original tensors and re-encode
    # the first batch with an independently reloaded checkpoint.
    with np.load(tmp, allow_pickle=False) as saved:
        if (not np.array_equal(saved["FLIGHT_ID"], ids)
                or not np.array_equal(saved["numeric"], adapter.numeric)
                or not np.array_equal(saved["contextual"], adapter.z)):
            raise ValueError("Embedding read-back failed")
    replica = Exporter(*restore(CHECKPOINT, cfg))
    size = min(len(frame), cfg["batch_size"])
    check = replica.predict(frame.head(size), cfg)
    np.testing.assert_allclose(check, scores[:size], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(replica.z, adapter.z[:size])
    tmp.replace(path)
    item = dict(month=month, rows=len(ids), path=path.as_posix(), sha256=digest(path),
                inference_seconds=seconds, bytes=path.stat().st_size)
    print(month, len(ids), seconds, flush=True)
    return meta, scores, item


def export():
    if RESULT.exists() or (OUT/"test.parquet").exists():
        raise FileExistsError("M4 already scored. Use report mode.")
    cfg = init()
    record = load(LOG/"m4.json")
    if not record["passed"] or record["checkpoint_sha256"] != digest(CHECKPOINT):
        raise ValueError("Checkpoint verification failed")
    split = Path("data/processed/splits.parquet")
    verify_split(split)
    cohort = pl.read_parquet(split)
    model, state = restore(CHECKPOINT, cfg)
    for directory in [EMB, OUT]:
        directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(checkpoint_sha256=digest(CHECKPOINT), categorical=CATS, numeric=NUMS,
                    contextual_width=len(CATS)*cfg["architecture"]["dim"],
                    contextual_dtype="float16", numeric_dtype="float32", files=[])
    test, inference_seconds = [], 0.
    source = pl.scan_parquet(cfg["features"])
    started = time.perf_counter()
    labels = ["ga_fit", "ga_fit", "ga_score", "validation", "test", "test"]
    offsets = {}
    for month, label in enumerate(labels, 7):
        if month > 10:
            locked = load(LOCK)
            if locked["checkpoint_sha256"] != digest(CHECKPOINT):
                raise ValueError("Changed checkpoint")
            decision = Decision(**locked["decision"])
        frame = source.filter(pl.col("MONTH") == month).collect()
        if frame["SPLIT"].unique().to_list() != [label]:
            raise ValueError("Wrong partition")
        offset = offsets.get(label, 0)
        expected = cohort.filter(pl.col("SPLIT") == label)["FLIGHT_ID"].slice(offset, len(frame))
        offsets[label] = offset + len(frame)
        meta, scores, item = extract_month(month, frame, model, state, cfg, expected.to_numpy())
        manifest["files"].append(item)
        if month == 10:
            decision = select(meta, scores)
            validation = OUT/"validation.parquet"
            predictions(meta, scores, decision).write_parquet(validation)
            evidence = dict(checkpoint_sha256=digest(CHECKPOINT), decision=asdict(decision),
                            validation_sha256=digest(validation))
            if LOCK.exists() and load(LOCK) != evidence:
                raise ValueError("October decision changed")
            write(LOCK, evidence)
        elif month > 10:
            test.append(predictions(meta, scores, decision))
            inference_seconds += item["inference_seconds"]
    if offsets != {"ga_fit": 1021396, "ga_score": 462871, "validation": 483711, "test": 934540}:
        raise ValueError("Unexpected cohort coverage")
    manifest["total_seconds"] = time.perf_counter()-started
    write(LOG/"embeddings.json", manifest)
    frame = pl.concat(test)
    validate_saved(frame, cohort.filter(pl.col("SPLIT")=="test")["FLIGHT_ID"], decision)
    path = OUT/"test.parquet"
    frame.write_parquet(path)
    if not pl.read_parquet(path).equals(frame):
        raise ValueError("Test read-back mismatch")
    row = dict(model="M4_TabTransformer", config_file=str(CONFIG), seed=cfg["seed"],
               run_id="m4_"+digest(CHECKPOINT)[:12], data_size=record["training_rows"],
               train_period="2015-01-01 to 2015-06-23", validation_period="2015-10",
               score_period="2015-11/12", score_rows=len(frame), train_time_seconds=record["training_seconds"],
               inference_seconds=inference_seconds, predictions_per_second=len(frame)/inference_seconds,
               peak_ram_mb=max(peak_mb(), record["peak_mb"]), peak_gpu_mb=record["gpu_mb"],
               device=record["device"], predictions_path=path.as_posix(), predictions_sha256=digest(path),
               config_sha256=digest(CONFIG), feature_sha256=cfg["feature_sha256"],
               checkpoint_sha256=digest(CHECKPOINT), **asdict(decision), **metrics(frame))
    write(RESULT, row)
    print(row)


def report():
    FIG.mkdir(parents=True, exist_ok=True)
    row = load(RESULT)
    if digest(row["predictions_path"]) != row["predictions_sha256"]:
        raise ValueError("Predictions changed")
    saved = pl.read_parquet(row["predictions_path"])
    for key, value in metrics(saved).items():
        np.testing.assert_allclose(value, row[key], rtol=1e-10)
    plots("transformer_standalone", saved, row, FIG)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field, title in zip(axes, ["loss", "ap"], ["Weighted training loss", "June holdout AP"]):
        for name, color in [("pilot", "#8b6025"), ("m4", "#006565")]:
            log = load(LOG/f"{name}.json")
            ax.plot([r["epoch"] for r in log["epochs"]], [r[field] for r in log["epochs"]],
                    "o-", color=color, label=name.upper())
        ax.set(xlabel="Epoch", ylabel=title)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(frameon=False)
    fig.savefig(FIG/"learning.png", dpi=150)
    plt.close(fig)
    runs = Path("results/metrics/runs.csv")
    with runs.open(newline="") as f:
        seen = {r["run_id"] for r in csv.DictReader(f)}
    if row["run_id"] not in seen:
        append_metrics(runs, row)
    m4 = pl.DataFrame([row])
    m4.write_csv("results/tables/m4.csv")
    baselines = pl.read_csv("results/tables/baselines.csv")
    pl.concat([baselines, m4.select(baselines.columns)], how="vertical_relaxed").write_csv(
        "results/tables/baselines_and_m4.csv")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["report"]:
        export()
    report()
