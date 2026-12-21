"""Binary classification metrics and chronological selection, shared across models."""
from dataclasses import asdict, dataclass
import time

import numpy as np
import polars as pl
import psutil
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score)


def checked(y, prob):
    y, prob = np.asarray(y), np.asarray(prob)
    if y.ndim != 1 or y.shape != prob.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned binary labels with both classes")
    if not (np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1):
        raise ValueError("Invalid probabilities")
    return y, prob


@dataclass(frozen=True)
class Decision:
    threshold: float
    validation_ap: float
    validation_f1: float

    def __post_init__(self):
        if not all(0 <= x <= 1 for x in asdict(self).values()):
            raise ValueError("Invalid frozen decision")


def select(validation, prob):
    if set(validation["SPLIT"].unique()) != {"validation"} or set(validation["MONTH"].unique()) != {10}:
        raise ValueError("Selection requires October validation only")
    y, prob = checked(validation["IS_DELAYED"], prob)
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    i = int(f1.argmax())  # Lowest threshold wins exact ties.
    return Decision(float(thresholds[i]), float(average_precision_score(y, prob)), float(f1[i]))


def predictions(meta, prob, decision):
    checked(meta["IS_DELAYED"], prob)
    if meta["FLIGHT_ID"].null_count() or meta["FLIGHT_ID"].n_unique() != meta.height:
        raise ValueError("Invalid flight IDs")
    return meta.select("FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED").with_columns(
        pl.Series("probability", np.asarray(prob, dtype=np.float64)),
        pl.Series("prediction", (np.asarray(prob) >= decision.threshold).astype(np.int8)))


def metrics(saved):
    y, prob = checked(saved["IS_DELAYED"], saved["probability"])
    pred = saved["prediction"].to_numpy()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(AP=float(average_precision_score(y, prob)), ROC_AUC=float(roc_auc_score(y, prob)),
                F1=float(f), recall=float(r), precision=float(p), accuracy=float(accuracy_score(y, pred)),
                prevalence=float(y.mean()), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def infer(model, partitions, config):
    """Model adapters expose predict(frame, config) returning scores in input order."""
    keys, scores, seconds = [], [], 0.0
    for frame in partitions:
        keys.append(frame.select("FLIGHT_ID", "MONTH", "DAY", "SPLIT", "IS_DELAYED"))
        x = frame.drop("FLIGHT_ID", "SPLIT", "IS_DELAYED")
        start = time.perf_counter()
        p = np.asarray(model.predict(x, config), dtype=np.float64)
        seconds += time.perf_counter() - start
        if p.shape != (frame.height,):
            raise ValueError("Prediction count mismatch")
        scores.append(p)
    return pl.concat(keys), np.concatenate(scores), seconds


def peak_mb():
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / 1024**2
    import resource
    import sys
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
