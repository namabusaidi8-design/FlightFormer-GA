"""Audit Phase 6, retime two older baselines without labels, and publish five plots."""
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import polars as pl

from src.data.pipeline import load_config
from src.evaluation.harness import Decision, metrics
from src.evaluate_baseline import validate_saved
from src.features.pipeline import FEATURES
from src.features.schedule import digest
from src.hybrid import Dataset, load
from src.scalability import CONFIG, EXTENDED, TOTAL, LOG, ROOT, check_design, design, save

FIG = Path("results/figures/phase6")
TABLES = Path("results/tables")
LABELS = {"matched":"XGBoost Jul-Sep", "extended":"XGBoost Jan-Sep",
          "M5":"M5 full hybrid", "M8":"M8 GA hybrid"}
COLORS = dict(matched="#355697", extended="#69747f", M5="#007868", M8="#b35814")
MEASURES = ["train_time_seconds","inference_seconds","predictions_per_second","peak_ram_mb",
            "AP","F1","end_to_end_seconds","preprocessing_seconds","threshold","validation_ap",
            "precision","recall","accuracy","ROC_AUC"]


def retime(ds, name, record):
    # Phase 3 timed transformation plus scoring. Replay only frozen booster calls
    # on unlabeled inputs for the same timing boundary as the new jobs.
    source = load(f"results/metrics/phase3/xgboost_{name}.json")
    path = LOG/f"timing_{name}.json"
    if not path.exists():
        if digest(source["checkpoint"]) != source["checkpoint_sha256"]:
            raise ValueError("Checkpoint mismatch")
        adapter = joblib.load(source["checkpoint"])
        adapter.model.set_param({"nthread":ds.base["threads"]})
        parts, duration = [], 0.
        for i in (10, 11):
            frame = pl.from_arrow(ds.source.read_row_group(i, columns=FEATURES))
            matrix = adapter.encoder.transform(frame)
            start = time.perf_counter()
            p = adapter.model.inplace_predict(matrix)
            duration += time.perf_counter()-start
            parts.append(p)
        reference = pl.read_parquet(record["predictions_path"], columns=["probability"])
        np.testing.assert_allclose(np.concatenate(parts), reference["probability"].to_numpy(),
                                   rtol=0, atol=1e-7)
        save(path, dict(seconds=duration, original_seconds=record["inference_seconds"],
                        checkpoint_sha256=source["checkpoint_sha256"], predictions_match=True))
    timing = load(path)
    if source["checkpoint_sha256"] != timing["checkpoint_sha256"] or not timing["predictions_match"]:
        raise ValueError("Timing record mismatch")
    record["inference_seconds"] = timing["seconds"]
    record["predictions_per_second"] = record["score_rows"]/timing["seconds"]


def audit(ds, cfg):
    plan = load(LOG/"design.json")
    if (digest(ds.paths["split_file"]) != plan["test_sha256"] or plan["params"] != ds.matched["params"]
            or plan["cohorts"] != check_design(cfg, ds) or digest(CONFIG) != plan["config_sha256"]
            or digest("results/metrics/phase5/masks.json") != plan["mask_sha256"]):
        raise ValueError("Experiment inputs changed")
    ref = pl.read_parquet(ds.paths["processed_flights"], columns=[
        "FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED"]).filter(pl.col("MONTH") >= 11)
    records = []
    selections = {}
    archive = LOG/"decisions.json"
    previous = load(archive) if archive.exists() else {}
    for model, n, seed in design(cfg):
        key = f"{model}_{n}_{seed}"
        record = load(LOG/f"{key}.json")
        if (record["run_id"] != key or record["config_sha256"] != plan["config_sha256"]
                or (record["model"],record["data_size"],record["seed"]) != (model,n,seed)
                or record["training_sha256"] != plan["cohorts"][f"{int(model=='extended')}_{n}"]
                or digest(record["predictions_path"]) != record["predictions_sha256"]):
            raise ValueError(f"Invalid record {key}")
        pred = pl.read_parquet(record["predictions_path"])
        if not pred.select(ref.columns).equals(ref):
            raise ValueError(f"Test rows changed: {key}")
        if record["source"] == "phase6":
            path = ROOT/f"{key}_selection.json"
            sel = load(path) if path.exists() else previous[key]
            selections[key] = sel
            if sel["config_sha256"] != plan["config_sha256"] or (previous and previous[key] != sel):
                raise ValueError(f"Selection archive mismatch: {key}")
            if sel["training_sha256"] != record["training_sha256"] or sel["params"]["seed"] != seed:
                raise ValueError(f"Selection mismatch: {key}")
            choice = sel["decision"]
        elif model in ("matched","extended"):
            choice = load(f"results/metrics/phase3/xgboost_{model}.json")["decision"]
            retime(ds, model, record)
        else:
            choice = load(f"results/metrics/phase5/{model}_october.json")["decision"]
        validate_saved(pred, ref["FLIGHT_ID"], Decision(**choice))
        if any(record[k] != v for k,v in choice.items()):
            raise ValueError(f"Decision changed: {key}")
        for metric, value in metrics(pred).items():
            if not np.isclose(record[metric], value, atol=1e-12, rtol=0):
                raise ValueError(f"Invalid {key} {metric}")
        expected = sum(record[k] for k in ("transformer_seconds","extraction_seconds",
                                           "search_seconds","train_time_seconds"))
        if not np.isclose(record["end_to_end_seconds"], expected):
            raise ValueError("Cost mismatch")
        records.append(record)
    if not archive.exists():
        save(archive, selections)
    return pl.DataFrame(records)


def summarize(rows):
    groups = ["model", "data_size", "selected_features", "transformer_seconds",
              "extraction_seconds", "search_seconds"]
    return rows.group_by(groups).agg(
        pl.len().alias("seeds"),
        *[f for k in MEASURES for f in [pl.col(k).mean().alias(k+"_mean"),
                                         pl.col(k).std(ddof=1).alias(k+"_sd")]]
    ).sort("model", "data_size")


def charts(table):
    FIG.mkdir(exist_ok=True, parents=True)
    for metric, title, ylabel in [
        ("train_time_seconds", "Final XGBoost fit time", "Seconds"),
        ("peak_ram_mb", "Peak downstream process memory", "Peak working set (MiB)"),
        ("AP", "Average precision on November-December flights", "Average precision"),
        ("predictions_per_second", "Throughput on precomputed inputs", "Flights per second")]:
        fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
        for name, label in LABELS.items():
            df = table.filter(pl.col("model")==name)
            ax.errorbar(df["data_size"].to_numpy(), df[metric+"_mean"].to_numpy(),
                        yerr=df[metric+"_sd"].to_numpy(), label=label, color=COLORS[name],
                        linewidth=2, marker="o", capsize=4)
        ax.set_xscale("log")
        ax.set_xticks([100000,1000000,TOTAL,EXTENDED], ["100k","1M","1.48M","4.31M"])
        ax.minorticks_off()
        ax.set(xlabel="Downstream training flights (log scale)", ylabel=ylabel)
        if metric != "AP":
            ax.set_ylim(bottom=0)
        if metric=="predictions_per_second":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        finish(fig, ax, title, metric)
    fig, ax = plt.subplots(figsize=(9,5.2), layout="constrained")
    # Separate both 43-feature cohorts and offset the three sizes within each group.
    labels = []
    for j, (name, label) in enumerate(LABELS.items()):
        df = table.filter(pl.col("model")==name)
        labels.append(f"{df['selected_features'][0]} inputs\n{label}")
        for i, (marker, size) in enumerate(zip(["o", "s", "^"], ["100k", "1M", "Full"])):
            ax.errorbar(j + (i-1)*.21, df["AP_mean"][i], yerr=df["AP_sd"][i],
                        color=("#355697", "#007868", "#b35814")[i],
                        marker=marker, markersize=7, capsize=4, linestyle="none",
                        label=size if j==0 else None)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set(ylabel="Average precision", xlim=(-.5, len(labels)-.5))
    finish(fig,ax,"Feature count and average precision","features")


def finish(fig, ax, title, filename):
    ax.set_title(title+"\nMean and sample SD across three downstream seeds", loc="left", pad=12)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1., .5))
    fig.savefig(FIG/f"{filename}.png", dpi=150)
    plt.close(fig)


def main():
    cfg = load_config(CONFIG)
    rows = audit(Dataset(), cfg)
    table = summarize(rows)
    if table.height != 12 or table["seeds"].to_list() != [3]*12:
        raise ValueError("Incomplete experiment grid")
    TABLES.mkdir(exist_ok=True, parents=True)
    rows.write_csv(TABLES/"scalability_runs.csv")
    table.write_csv(TABLES/"scalability.csv")
    charts(table)
    print(table.select("model","data_size", *[k+"_mean" for k in MEASURES[:7]]).rows())


if __name__ == "__main__":
    main()
