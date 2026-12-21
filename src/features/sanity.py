"""Small forward-only pipeline check. No threshold tuning or final test access."""
import json
import platform
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import polars as pl
import psutil
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

from src.run_smoke import append_metrics
from src.data.policy import RAW_SHA256
from .pipeline import FEATURES, CATEGORIES, NUMERIC, validate
from .schedule import C, CONFIG, digest, inputs


class Encoder:
    """Fit per model and training period. Reserve category zero for unseen values."""

    def fit(self, train):
        validate(train.columns)
        self.vocab = {c: dict(zip(train[c].unique().sort().to_list(),
                                  range(1, train[c].n_unique() + 1))) for c in CATEGORIES}
        self.duration = train["SCHEDULED_TIME"].median()
        if self.duration is None:
            raise ValueError("Missing duration training data")
        return self

    def transform(self, frame):
        validate(frame.columns)
        return frame.with_columns(
            *[C(c).replace_strict(v, default=0, return_dtype=pl.UInt32) for c, v in self.vocab.items()],
            C("SCHEDULED_TIME").fill_null(self.duration)).to_numpy(order="c").astype(np.float32)


def matrix(features, labels):
    return xgb.DMatrix(features, label=labels, feature_names=FEATURES,
                       feature_types=["c"] * len(CATEGORIES) + ["q"] * len(NUMERIC), nthread=4)


def peak_mb():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def run():
    cfg, paths = inputs()
    manifest = json.loads(Path(f"results/metrics/features_{cfg['version']}.json").read_text())
    if digest(manifest["path"]) != manifest["sha256"] or digest(CONFIG) != manifest["config_sha256"]:
        raise ValueError("Feature manifest mismatch")
    seed = cfg["seed"]

    def sample(split, count):
        return pl.scan_parquet(manifest["path"]).filter(C("SPLIT") == split).collect().sample(
            n=count, seed=seed, shuffle=True).sort("FLIGHT_ID")

    train = sample("ga_fit", cfg["train_rows"])
    score = sample("ga_score", cfg["evaluation_rows"])
    if set(train["MONTH"].unique()) != {7, 8} or set(score["MONTH"].unique()) != {9}:
        raise ValueError("Wrong sanity partitions")
    encoder = Encoder().fit(train.select(FEATURES))
    y = score["IS_DELAYED"].to_numpy()
    fit = matrix(encoder.transform(train.select(FEATURES)), train["IS_DELAYED"].to_numpy())
    evaluate = matrix(encoder.transform(score.select(FEATURES)), y)
    start = perf_counter()
    model = xgb.train(dict(cfg["model"], objective="binary:logistic", seed=seed),
                      fit, num_boost_round=cfg["rounds"])
    elapsed = perf_counter() - start
    prob = model.predict(evaluate)
    pred = (prob >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    run_id = uuid4().hex
    out = Path(f"results/predictions/phase2_{run_id}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    score.select("FLIGHT_ID", "IS_DELAYED").with_columns(
        pl.Series("probability", prob), pl.Series("prediction", pred)).write_csv(out)
    row = dict(model="phase2_xgb_sanity", config_file=CONFIG, seed=seed, data_size=train.height,
               train_time_seconds=elapsed, peak_ram_mb=peak_mb(), AP=float(average_precision_score(y, prob)),
               F1=float(f1), recall=float(recall), precision=float(precision),
               ROC_AUC=float(roc_auc_score(y, prob)), accuracy=float((y == pred).mean()),
               raw_sha256=RAW_SHA256, predictions_path=out.as_posix(), feature_columns="|".join(FEATURES),
               raw_data_path=paths["raw_flights"], run_id=run_id, threshold=0.5,
               train_period="2015-07/08", score_period="2015-09", score_rows=len(y),
               prevalence=float(y.mean()), feature_sha256=manifest["sha256"],
               config_sha256=digest(CONFIG), predictions_sha256=digest(out), platform=platform.platform(),
               xgboost=xgb.__version__)
    append_metrics(Path("results/metrics/runs.csv"), row)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    run()
