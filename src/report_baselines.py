"""Verify saved predictions and reproduce the comparison without rerunning models."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve

from src.evaluate_baseline import FROZEN, validate_saved
from src.evaluation.harness import Decision, metrics
from src.features.schedule import digest
from src.run_smoke import append_metrics
from src.train_baselines import LOG

FIG = Path("results/figures/phase3")
TABLE = Path("results/tables/baselines.csv")
RUNS = Path("results/metrics/runs.csv")


def plots(key, frame, row, directory=FIG):
    p, r, _ = precision_recall_curve(frame["IS_DELAYED"], frame["probability"], drop_intermediate=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    name, window = key.split("_")
    title = {"forest":"Random Forest", "logistic":"Logistic Regression", "xgboost":"XGBoost", "transformer":"TabTransformer"}[name]
    fig.suptitle(f"{title} ({window})  |  November and December 2015", fontsize=14)
    left.plot(r, p, color="#006565", label=f"AP {row['AP']:.4f}")
    left.axhline(row["prevalence"], color="#667085", ls="--", label="Prevalence")
    left.scatter(row["recall"], row["precision"], color="#c45110", s=48, zorder=4,
                 label=f"October threshold {row['threshold']:.3f}")
    left.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
    left.legend(frameon=False)
    cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
    right.imshow(cm, cmap="Blues", vmin=0)
    labels = ["Under 15 min", "Delayed"]
    right.set_xticks([0, 1], labels)
    right.set_yticks([0, 1], labels)
    right.set(xlabel="Predicted", ylabel="Actual")
    for (i, j), value in np.ndenumerate(cm):
        right.text(j, i, f"{value:,}", ha="center", va="center", fontsize=14,
                   color="white" if value > cm.max()*0.55 else "#153047")
    fig.savefig(directory / f"{key}.png", dpi=150)
    plt.close(fig)


def report():
    frozen = json.loads(FROZEN.read_text())
    FIG.mkdir(exist_ok=True, parents=True)
    TABLE.parent.mkdir(exist_ok=True, parents=True)
    with RUNS.open(newline="") as f:
        known = {r["run_id"] for r in csv.DictReader(f)}
    rows, reference = [], None
    for key, model in frozen["models"].items():
        row = json.loads((LOG / f"{key}_test.json").read_text())
        if row["selection_sha256"] != digest(FROZEN) or digest(row["predictions_path"]) != row["predictions_sha256"]:
            raise ValueError(f"Checksum mismatch: {key}")
        frame = pl.read_parquet(row["predictions_path"])
        keys = frame.select("FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED")
        if reference is None:
            reference = keys
        if not keys.equals(reference):
            raise ValueError(f"Cohort or label mismatch: {key}")
        validate_saved(frame, reference["FLIGHT_ID"], Decision(**model["decision"]))
        for field, value in metrics(frame).items():
            if not np.isclose(value, row[field], atol=1e-12, rtol=0):
                raise ValueError(f"Metric mismatch: {key} {field}")
        plots(key, frame, row)
        rows.append(row)
        if row["run_id"] not in known:
            append_metrics(RUNS, row)
        print(key, *(round(row[k], 6) for k in ["AP","ROC_AUC","F1","recall","precision","accuracy",
                                                 "threshold","prevalence","train_time_seconds",
                                                 "inference_seconds","peak_ram_mb"]))
    pl.DataFrame(rows).select("model", "data_size", "validation_ap", "threshold", "AP", "ROC_AUC",
        "F1", "recall", "precision", "accuracy", "prevalence", "TN", "FP", "FN", "TP",
        "train_time_seconds", "inference_seconds", "predictions_per_second", "peak_ram_mb",
        "predictions_path").write_csv(TABLE)


if __name__ == "__main__":
    report()
