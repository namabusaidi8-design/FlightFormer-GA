"""Audit Phase 5 predictions and build comparisons without running inference."""
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.evaluate_baseline import validate_saved
from src.evaluation.harness import metrics, select
from src.hybrid import FIG, LOG, CONFIG, ROOT, PRED, digest, load, load_config
from src.optimization.search import controls, objective
from src.train_baselines import save

METRICS = ["AP", "F1", "ROC_AUC", "precision", "recall", "accuracy"]
COSTS = ["train_time_seconds", "inference_seconds", "peak_ram_mb"]


def audit_search(name, mask):
    search = load(LOG / f"{name}_search.json")
    params = search["search_config"]
    history = search["generations"]
    if (search["indices"] != mask or len(history) != params["generations"]
            or search["evaluations"] + search["cache_hits"] != len(history)*params["population"]):
        raise ValueError(f"Search totals differ: {name}")
    previous = -np.inf
    for event in history:
        value = objective(event["ap"], event["count"], search["width"], params["penalty"])
        if (value < previous or abs(event["fitness"]-value)>1e-12
                or event["mask"].count("1") != event["count"]):
            raise ValueError(f"Fitness trace mismatch: {name}")
        previous = value
    if [i for i, bit in enumerate(history[-1]["mask"]) if bit=="1"] != mask:
        raise ValueError("Winning mask differs")
    return search


def verify(key, indices, reference, params):
    record = load(LOG/f"{key}.json")
    frozen = load(LOG/f"{key}_october.json")
    if (frozen["indices"] != indices or record["selected_features"] != len(indices)
            or frozen["params"] != params or record["config_sha256"] != digest(CONFIG)
            or digest(ROOT/f"{key}.ubj") != frozen["checkpoint"]
            or digest(record["predictions_path"]) != record["predictions_sha256"]
            or record["data_size"] != 1484267 or digest(PRED/f"{key}_validation.parquet") != frozen["validation_sha256"]):
        raise ValueError(f"Run metadata differs: {key}")
    val = pl.read_parquet(PRED/f"{key}_validation.parquet").with_columns(pl.lit("validation").alias("SPLIT"))
    decision = select(val, val["probability"])
    if len(val) != 483711 or asdict(decision) != frozen["decision"] or record["threshold"] != decision.threshold:
        raise ValueError(f"Invalid October selection: {key}")
    saved = pl.read_parquet(record["predictions_path"])
    validate_saved(saved, reference["FLIGHT_ID"], decision)
    if not saved.select(reference.columns).equals(reference):
        raise ValueError(f"Paired labels differ: {key}")
    for k, v in metrics(saved).items():
        if not np.isclose(v, record[k], rtol=0, atol=1e-12):
            raise ValueError(f"{key}: {k} differs")
    return record


def report():
    cfg = load_config(CONFIG)
    baseline = load("results/metrics/phase3/xgboost_matched_test.json")
    ref = pl.read_parquet(baseline["predictions_path"], columns=["FLIGHT_ID","MONTH","DAY","IS_DELAYED"])
    masks = load(LOG/"masks.json")["masks"]
    random_masks = controls(cfg["seed"], 174, len(masks["M8"]), cfg["repetitions"])
    if len(set(tuple(x) for x in random_masks.values())) != 10 or any(masks[k]!=v for k,v in random_masks.items()):
        raise ValueError("Random controls do not reproduce")
    searches = {key: audit_search(key, masks[key]) for key in ["M6", "M8"]}
    if searches["M6"]["sample_sha256"] != searches["M8"]["sample_sha256"]:
        raise ValueError("Search cohorts differ")
    params = load(cfg["matched"])["params"]
    masks["M5"] = list(range(174))
    rows = {k: verify(k, v, ref, params) for k,v in sorted(masks.items())}
    m7 = [rows[k] for k in random_masks]
    stats = {field: [float(np.mean(values)), float(np.std(values, ddof=1))]
             for field in METRICS+COSTS for values in [[r[field] for r in m7]]}
    summary = dict(repetitions=len(m7), mean_and_sample_sd=stats,
                   median_fit_seconds=float(np.median([r["train_time_seconds"] for r in m7])),
                   median_inference_with_io_seconds=float(np.median([r["inference_with_io_seconds"] for r in m7])),
                   m8_minus_matched=rows["M8"]["AP"]-baseline["AP"],
                   m8_minus_m5=rows["M8"]["AP"]-rows["M5"]["AP"],
                   m8_minus_random_mean=rows["M8"]["AP"]-stats["AP"][0],
                   random_runs_beating_m8=sum(r["AP"]>rows["M8"]["AP"] for r in m7))
    repeat_path = LOG/"timing_repeat.json"
    if repeat_path.exists():
        repeat = load(repeat_path)
        summary["timing_note"] = "M7-10 wall times are outliers. Raw means retained. Use medians for typical costs."
        summary["repeat"] = repeat
    save(LOG/"comparison.json", summary)
    pl.DataFrame(list(rows.values())).select("model", "selected_features", "threshold", "validation_ap",
        *METRICS, *COSTS, "inference_with_io_seconds", "predictions_path").write_csv("results/tables/phase5.csv")
    table = []
    for name, r, count in [("Matched XGBoost", baseline, 43),
                            ("M4", load("results/metrics/phase4/test.json"), 39),
                            ("M5", rows["M5"], 174), ("M6", rows["M6"], len(masks["M6"])),
                            ("M7 mean", {k:v[0] for k,v in stats.items()}, len(masks["M8"])),
                            ("M7 sample SD", {k:v[1] for k,v in stats.items()}, 0),
                            ("M8", rows["M8"], len(masks["M8"]))]:
        table.append({"model":name, "features":count, **{k:r[k] for k in METRICS+COSTS}})
    pl.DataFrame(table).write_csv("results/tables/hybrid_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, color in [("M6","#9c520c"),("M8","#006565")]:
        h = searches[name]["generations"]
        axes[0].plot([r["generation"] for r in h], [r["fitness"] for r in h],
                     "o-", color=color, label=name)
    axes[0].set(xlabel="Generation", ylabel="Best penalized September AP", xticks=[1,5,10,15])
    axes[0].legend(frameon=False)
    axes[1].scatter(range(1,11), [r["AP"] for r in m7], color="#64748b", label="M7 subsets")
    for k, c in [("M5","#9c520c"), ("M8","#006565")]:
        axes[1].axhline(rows[k]["AP"], color=c, label=k)
    axes[1].set(xlabel="Random subset", ylabel="November-December AP", xticks=range(1,11))
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5,1.16), ncol=3)
    fig.savefig(FIG/"search_and_controls.png", dpi=150)
    plt.close(fig)
    print(summary)


if __name__ == "__main__":
    report()
