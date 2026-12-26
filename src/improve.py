"""Improved XGBoost: more history features, native categories, October tuning.

Run from the repository root:
    python -m src.improve tune     # January-September fit, October selection
    python -m src.improve test     # November-December, once, after tuning

A separate task, predicting a few hours before departure (needs the Kaggle flights.csv):
    python -m src.improve tune --horizon 2 --out results/horizon2
    python -m src.improve test --horizon 2 --out results/horizon2

November-December results were seen before this work, so treat them as exploratory.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src import shorthorizon
from src.data.policy import RAW_SHA256
from src.evaluation.harness import metrics, peak_mb, select
from src.features.pipeline import CATEGORIES, FEATURES
from src.features.schedule import digest

MANIFEST = Path("results/metrics/features_v1.json")
REFERENCE = Path("results/metrics/phase3/xgboost_extended.json")
# features_v1 has no delay minutes, so publication time cannot be checked per flight.
# Using service dates up to D-4 stays before the noon UTC D-1 cutoff for any
# departure delay below about 48 hours.
LAG = 4
SMOOTHING = 20
SEED = 42
OCTOBER_FIRST, NOVEMBER_FIRST = 274, 305  # day of year, 2015
# Month as a circle, so December sits next to January. Replaces MONTH and DAY_OF_YEAR,
# whose November-December values never appear in January-September training.
CALENDAR = [f for f in FEATURES if f not in ("MONTH", "DAY_OF_YEAR")] + ["MONTH_SIN", "MONTH_COS"]
GROUPS = {
    "FLIGHT": ["AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT"],
    "ORIGIN_HOUR": ["ORIGIN_AIRPORT", "DEP_HOUR"],
    "DEST_HOUR": ["DESTINATION_AIRPORT", "ARR_HOUR"],
    "CARRIER_ORIGIN": ["AIRLINE", "ORIGIN_AIRPORT"],
    "CARRIER_ROUTE": ["AIRLINE_ROUTE"],
}
RECENT = {"ALL": [], "ORIGIN": ["ORIGIN_AIRPORT"], "CARRIER": ["AIRLINE"]}


def daily_totals(frame, keys, day):
    """Cumulative flights and delays per group, indexed by [group, day of year]."""
    if keys:
        ids = frame.select(pl.struct(keys).rank("dense")).to_series().to_numpy().astype(np.int64) - 1
    else:
        ids = np.zeros(frame.height, dtype=np.int64)
    n = np.zeros((ids.max() + 1, max(367, day.max() + 1)), dtype=np.int32)
    y = np.zeros_like(n)
    np.add.at(n, (ids, day), 1)
    np.add.at(y, (ids, day), frame["IS_DELAYED"].to_numpy().astype(np.int32))
    return ids, n.cumsum(axis=1, dtype=np.int32), y.cumsum(axis=1, dtype=np.int32)


def window(ids, total, day, length=None):
    end = np.maximum(day - LAG, 0)
    value = total[ids, end]
    if length:
        value = value - total[ids, np.maximum(end - length, 0)]
    return value.astype(np.float32)


def history_features(frame):
    """Fourteen lagged delay statistics. A flight never sees days after D-4."""
    day = frame["DAY_OF_YEAR"].to_numpy().astype(np.int64)
    everyone = daily_totals(frame, [], day)
    columns = {}

    def rate(ids, n, y, length):
        count, delayed = window(ids, n, day, length), window(ids, y, day, length)
        ids0, n0, y0 = everyone
        total = window(ids0, n0, day, length)
        prior = window(ids0, y0, day, length) / np.maximum(total, 1)
        return ((delayed + SMOOTHING * prior) / (count + SMOOTHING)).astype(np.float32)

    for name, keys in GROUPS.items():
        ids, n, y = daily_totals(frame, keys, day)
        columns[f"{name}_RATE"] = rate(ids, n, y, None)
        columns[f"{name}_RATE_28D"] = rate(ids, n, y, 28)
        if name == "FLIGHT":
            columns["FLIGHT_HISTORY_COUNT"] = window(ids, n, day)
    for name, keys in RECENT.items():
        columns[f"{name}_RATE_3D"] = rate(*daily_totals(frame, keys, day), 3)
    return pl.DataFrame(columns)


def add_month_cycle(frame):
    angle = (pl.col("MONTH") - 1) * (2 * np.pi / 12)
    return frame.with_columns(angle.sin().cast(pl.Float32).alias("MONTH_SIN"),
                              angle.cos().cast(pl.Float32).alias("MONTH_COS"))


def gapped_split(frame):
    """Leave out the last days before each period, whose labels would not be known yet."""
    day = pl.col("DAY_OF_YEAR")
    train = frame.filter((pl.col("MONTH") <= 9) & (day <= OCTOBER_FIRST - LAG))
    valid = frame.filter((pl.col("MONTH") == 10) & (day <= NOVEMBER_FIRST - LAG))
    return train, valid


def load(args):
    if args.verify and digest(args.features) != json.loads(MANIFEST.read_text())["sha256"]:
        raise ValueError("Feature table differs from the manifest. Run `git lfs pull`.")
    frame = add_month_cycle(pl.read_parquet(args.features))
    extra = history_features(frame)
    frame = pl.concat([frame, extra], how="horizontal")
    names = extra.columns
    if args.horizon:
        # FLIGHT_ID joins the two tables, so the raw file must be the pinned one.
        if args.verify and digest(args.raw) != RAW_SHA256:
            raise ValueError("Unexpected flights.csv")
        raw = pl.read_csv(args.raw, columns=shorthorizon.RAW_COLUMNS,
                          schema_overrides={"ORIGIN_AIRPORT": pl.String,
                                            "DESTINATION_AIRPORT": pl.String})
        late = shorthorizon.features(raw, args.horizon)
        order = frame["FLIGHT_ID"]
        frame = frame.join(late.with_columns(pl.col("FLIGHT_ID").cast(order.dtype)),
                           on="FLIGHT_ID", how="left", maintain_order="left", validate="1:1")
        names = names + [c for c in late.columns if c != "FLIGHT_ID"]
    return frame, names


def accuracy_threshold(y, scores):
    """Threshold with the highest accuracy, including flagging nothing."""
    order = np.argsort(-scores, kind="stable")
    hit, ranked = y[order], scores[order]
    correct = (len(y) - y.sum()) + np.cumsum(2 * hit.astype(np.int64) - 1)
    last = np.append(ranked[1:] != ranked[:-1], True)  # cut only between distinct scores
    i = np.flatnonzero(last)[correct[last].argmax()]
    return float(ranked[i]) if correct[i] > len(y) - y.sum() else 2.0


def encode(frame, names, vocab, duration, native):
    """Category codes come from January-September only."""
    x = np.empty((frame.height, len(names)), dtype=np.float32)
    for i, name in enumerate(names):
        if name in CATEGORIES:
            codes = frame[name].replace_strict(vocab[name], default=None, return_dtype=pl.Int32)
            # Native mode: unseen is missing. Numeric mode (as in Phase 3): unseen is 0.
            codes = codes.cast(pl.Float32) if native else codes.fill_null(-1) + 1
            x[:, i] = codes.to_numpy()
        elif name == "SCHEDULED_TIME":
            x[:, i] = frame[name].fill_null(duration).to_numpy()
        else:
            x[:, i] = frame[name].to_numpy()
    return x


def pick(x, names, wanted, native):
    """Columns for one variant from a matrix that was encoded once in native mode."""
    part = x[:, [names.index(n) for n in wanted]]
    if not native:
        for i, name in enumerate(wanted):
            if name in CATEGORIES:
                part[:, i] = np.nan_to_num(part[:, i], nan=-1) + 1
    return part


class Parts(xgb.DataIter):
    """Feed XGBoost in slices, so no variant needs a second full copy of the data."""

    def __init__(self, x, y, names, wanted, native, size=250_000):
        self.args, self.y, self.size, self.pos = (names, wanted, native), y, size, 0
        self.x = x
        super().__init__()

    def reset(self):
        self.pos = 0

    def next(self, input_data):
        if self.pos >= len(self.y):
            return False
        part = slice(self.pos, self.pos + self.size)
        self.pos += self.size
        _, wanted, native = self.args
        types = ["c" if native and n in CATEGORIES else "q" for n in wanted]
        input_data(data=pick(self.x[part], *self.args), label=self.y[part],
                   feature_names=wanted, feature_types=types)
        return True


def matrix(x, y, names, wanted, native, ref=None):
    return xgb.QuantileDMatrix(Parts(x, y, names, wanted, native),
                               enable_categorical=native, ref=ref)


def variants(new_names, reference):
    """(name, features, native categories, parameters, rounds, early stop, weight power)."""
    params = dict(reference)
    rounds = params.pop("rounds")
    both = CALENDAR + new_names
    tuned = dict(params, eta=0.03, min_child_weight=20, reg_lambda=5)
    yield "reference", FEATURES, False, params, rounds, False, 1.0
    yield "month_cycle", CALENDAR, False, params, rounds, False, 1.0
    yield "new_features", both, False, params, rounds, False, 1.0
    yield "native_categories", both, True, params, rounds, False, 1.0
    for depth in (4, 6, 8):
        for native in (False, True):
            name = f"tuned_depth{depth}_{'native' if native else 'numeric'}"
            yield name, both, native, dict(tuned, max_depth=depth), 2000, True, 1.0
    # Class weight: full ratio above, square root and none here.
    for label, power in (("sqrt_weight", 0.5), ("no_weight", 0.0)):
        yield f"tuned_{label}", both, True, dict(tuned, max_depth=6), 2000, True, power


def precision_threshold(y, scores, target=0.5):
    """Lowest threshold whose alerts are right at least `target` of the time."""
    order = np.argsort(-scores, kind="stable")
    hit, ranked = y[order], scores[order]
    precision = np.cumsum(hit) / np.arange(1, len(y) + 1)
    last = np.append(ranked[1:] != ranked[:-1], True)
    good = np.flatnonzero(last & (precision >= target) & (np.arange(len(y)) >= 99))
    return float(ranked[good[-1]]) if len(good) else 2.0


def operating_point(y, scores, threshold):
    flag = scores >= threshold
    caught = int((flag & (y == 1)).sum())
    return dict(accuracy=float((flag == y).mean()), recall=caught / int(y.sum()),
                precision=caught / int(flag.sum()) if flag.any() else None,
                flagged_share=float(flag.mean()))


def tune(args):
    out, models = Path(args.out), Path(args.out) / "models"
    if (out / "selection.json").exists():
        raise SystemExit(f"{out}/selection.json exists. Use a new --out folder.")
    models.mkdir(parents=True, exist_ok=True)
    frame, new_names = load(args)
    train, valid = gapped_split(frame)
    del frame
    vocab = {c: {v: i for i, v in enumerate(train[c].unique().sort().to_list())}
             for c in CATEGORIES}
    duration = train["SCHEDULED_TIME"].median()
    y, yv = train["IS_DELAYED"].to_numpy().copy(), valid["IS_DELAYED"].to_numpy().copy()
    # Encode once, then drop the text columns, which take most of the memory.
    every = FEATURES + ["MONTH_SIN", "MONTH_COS"] + new_names
    x, xv = (encode(part, every, vocab, duration, True) for part in (train, valid))
    train_rows = train.height
    valid = valid.select("SPLIT", "MONTH", "IS_DELAYED")
    del train
    ratio = float((len(y) - y.sum()) / y.sum())
    reference = json.loads(REFERENCE.read_text())["params"]
    trials = []
    for name, names, native, params, rounds, stop, power in variants(new_names, reference):
        started = perf_counter()
        fit = matrix(x, y, every, names, native)
        check = matrix(xv, yv, every, names, native, ref=fit)
        booster = xgb.train(
            dict(params, objective="binary:logistic", eval_metric="aucpr", seed=args.seed,
                 scale_pos_weight=ratio ** power, nthread=os.cpu_count()),
            fit, num_boost_round=min(rounds, args.max_rounds), evals=[(check, "october")],
            early_stopping_rounds=200 if stop else None, verbose_eval=False)
        used = booster.best_iteration + 1 if stop else booster.num_boosted_rounds()
        scores = booster.predict(check, iteration_range=(0, used))
        decision = select(valid, scores)
        booster[:used].save_model(models / f"{name}.ubj")
        trials.append(dict(name=name, features=names, native=native, params=params, rounds=used,
                           feature_count=len(names), weight_power=power,
                           fit_seconds=perf_counter() - started,
                           october_ap=decision.validation_ap, october_f1=decision.validation_f1,
                           threshold=decision.threshold,
                           accuracy_threshold=accuracy_threshold(yv, scores),
                           precision_threshold=precision_threshold(yv, scores)))
        print(f"{name:24s} rounds={used:5d} October AP={decision.validation_ap:.4f}", flush=True)
        del fit, check, booster
    best = max(trials, key=lambda t: t["october_ap"])
    (out / "selection.json").write_text(json.dumps(dict(
        best=best["name"], trials=trials, duration=duration, lag_days=LAG, horizon=args.horizon,
        seed=args.seed, train_rows=train_rows, october_rows=valid.height,
        process_peak_mb=peak_mb(),
        vocab={c: list(v) for c, v in vocab.items()}), indent=2))
    print("Selected on October:", best["name"])


def test(args):
    out = Path(args.out)
    if (out / "test.json").exists():
        raise SystemExit("Test was already scored. It is not rerun.")
    chosen = json.loads((out / "selection.json").read_text())
    trials = {t["name"]: t for t in chosen["trials"]}
    if chosen["horizon"] != args.horizon:
        raise SystemExit("Use the same --horizon as in tuning.")
    frame, _ = load(args)
    held = frame.filter(pl.col("MONTH") >= 11)
    del frame
    vocab = {c: {v: i for i, v in enumerate(values)} for c, values in chosen["vocab"].items()}
    y = held["IS_DELAYED"].to_numpy()
    results, scores = {}, {}
    for label, name in (("reference", "reference"), ("improved", chosen["best"])):
        t = trials[name]
        x = encode(held, t["features"], vocab, chosen["duration"], t["native"])
        booster = xgb.Booster(model_file=out / "models" / f"{name}.ubj")
        types = ["c" if t["native"] and n in CATEGORIES else "q" for n in t["features"]]
        data = xgb.DMatrix(x, feature_names=t["features"], feature_types=types,
                           enable_categorical=t["native"])
        started = perf_counter()
        scores[label] = booster.predict(data)
        seconds = perf_counter() - started
        saved = held.select("FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED").with_columns(
            pl.Series("probability", scores[label].astype(np.float64)),
            pl.Series("prediction", (scores[label] >= t["threshold"]).astype(np.int8)))
        saved.write_parquet(out / f"{label}_test.parquet")
        results[label] = dict(model=name, feature_count=len(t["features"]),
                              fit_seconds=t["fit_seconds"], inference_seconds=seconds,
                              **metrics(saved))
        # Thresholds were all fixed on October.
        results[label]["operating_points"] = {
            "most_accurate": operating_point(y, scores[label], t["accuracy_threshold"]),
            "half_of_alerts_right": operating_point(y, scores[label], t["precision_threshold"])}
    results["always_on_time_accuracy"] = float(1 - y.mean())
    # Resample whole days, because flights on one day are not independent.
    _, day = np.unique(held["DAY_OF_YEAR"].to_numpy(), return_inverse=True)
    rng, days, gains = np.random.default_rng(chosen["seed"]), day.max() + 1, []
    for _ in range(args.bootstrap):
        weight = np.bincount(rng.integers(0, days, days), minlength=days)[day]
        gains.append(average_precision_score(y, scores["improved"], sample_weight=weight)
                     - average_precision_score(y, scores["reference"], sample_weight=weight))
    results["ap_gain"] = results["improved"]["AP"] - results["reference"]["AP"]
    results["ap_gain_95ci"] = np.percentile(gains, [2.5, 97.5]).tolist()
    results["horizon_hours"] = args.horizon
    results["status"] = "exploratory: November-December was examined before this work"
    (out / "test.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "test"])
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--out", default="results/improved")
    parser.add_argument("--horizon", type=int, default=0,
                        help="hours before departure; 0 keeps the day-ahead task")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--max-rounds", type=int, default=2000)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED, help="repeat with 43 and 44")
    parser.add_argument("--no-verify", dest="verify", action="store_false",
                        help="skip the hash check (stand-in data only)")
    args = parser.parse_args(argv)
    (tune if args.stage == "tune" else test)(args)


if __name__ == "__main__":
    main()
