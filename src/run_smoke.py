import argparse
import platform
import sys
from uuid import uuid4

from src.data.pipeline import validate_features
import csv
import hashlib
import math
import random
import time
from pathlib import Path

import psutil
import yaml


DEFAULT_CONFIG = "configs/smoke.yaml"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Smoke config must contain a YAML mapping: {path}")
    return config


def ensure_smoke_csv(path, rows, seed):
    if path.exists():
        raise FileExistsError("Synthetic input must use a new path")
    if rows < 2:
        raise ValueError("Smoke data must contain at least two rows")

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["x1", "x2", "IS_DELAYED"])
        writer.writeheader()
        for _ in range(rows):
            x1 = rng.gauss(0, 1)
            x2 = rng.gauss(0, 1)
            target = int(0.8 * x1 - 0.5 * x2 + rng.gauss(0, 1) > 0)
            writer.writerow(
                {"x1": round(x1, 6), "x2": round(x2, 6), "IS_DELAYED": target}
            )


def build_flight_smoke_csv(source_path, output_path, rows, feature_columns):
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Raw flights CSV not found: {source_path}")

    validate_features(feature_columns)
    required = {"CANCELLED", "DEPARTURE_DELAY", *feature_columns}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with source_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing_columns = sorted(required.difference(reader.fieldnames or []))
        if missing_columns:
            raise ValueError(
                f"Raw flights CSV is missing required columns: {', '.join(missing_columns)}"
            )
        with output_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=["FLIGHT_ID", *feature_columns, "IS_DELAYED"],
            )
            writer.writeheader()
            for row_id, raw_row in enumerate(reader):
                try:
                    cancelled = int(raw_row["CANCELLED"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid CANCELLED value at raw CSV row {row_id + 2}"
                    ) from error
                departure_delay = raw_row["DEPARTURE_DELAY"]
                if cancelled != 0 or departure_delay in (None, ""):
                    continue
                try:
                    delayed = float(departure_delay) >= 15
                except ValueError as error:
                    raise ValueError(
                        f"Invalid DEPARTURE_DELAY at raw CSV row {row_id + 2}"
                    ) from error
                writer.writerow(
                    {
                        "FLIGHT_ID": row_id,
                        **{column: raw_row[column] for column in feature_columns},
                        "IS_DELAYED": int(delayed),
                    }
                )
                written += 1
                if written == rows:
                    break

    if written < rows:
        raise ValueError(
            f"Only {written} eligible rows found in the raw data "
            f"sample; {rows} required."
        )


def average_precision(labels, probabilities):
    positive_count = sum(labels)
    if positive_count == 0:
        return 0.0

    ranked = sorted(zip(probabilities, labels), reverse=True)
    true_positives = 0
    total = 0
    score = 0.0
    index = 0
    while index < len(ranked):
        threshold = ranked[index][0]
        group_positives = 0
        group_size = 0
        while index < len(ranked) and ranked[index][0] == threshold:
            group_positives += ranked[index][1]
            group_size += 1
            index += 1
        true_positives += group_positives
        total += group_size
        score += (group_positives / positive_count) * (true_positives / total)
    return score


def roc_auc(labels, probabilities):
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return 0.0

    ranked = sorted(zip(probabilities, labels))
    positive_rank_sum = 0.0
    index = 0
    while index < len(ranked):
        end = index + 1
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(label for _, label in ranked[index:end])
        index = end

    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2
    ) / (positive_count * negative_count)


def sigmoid(value):
    value = max(-35.0, min(35.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def fit_logistic_regression(features, labels, epochs, learning_rate):
    feature_count = len(features[0])
    means = []
    scales = []
    for column in range(feature_count):
        observed = [row[column] for row in features if row[column] is not None]
        mean = sum(observed) / len(observed) if observed else 0.0
        variance = (
            sum((value - mean) ** 2 for value in observed) / len(observed)
            if observed
            else 0.0
        )
        means.append(mean)
        scales.append(math.sqrt(variance) or 1.0)

    normalized = [
        [
            ((value if value is not None else means[column]) - means[column])
            / scales[column]
            for column, value in enumerate(row)
        ]
        for row in features
    ]
    weights = [0.0] * feature_count
    intercept = 0.0

    for _ in range(epochs):
        weight_gradients = [0.0] * feature_count
        intercept_gradient = 0.0
        for row, label in zip(normalized, labels):
            probability = sigmoid(intercept + sum(weight * value for weight, value in zip(weights, row)))
            error = probability - label
            intercept_gradient += error
            for column, value in enumerate(row):
                weight_gradients[column] += error * value

        sample_count = len(labels)
        intercept -= learning_rate * intercept_gradient / sample_count
        weights = [
            weight - learning_rate * gradient / sample_count
            for weight, gradient in zip(weights, weight_gradients)
        ]

    return means, scales, weights, intercept


def predict_probabilities(features, model):
    means, scales, weights, intercept = model
    return [
        sigmoid(
            intercept
            + sum(
                weight
                * (
                    (
                        value
                        if value is not None
                        else means[column]
                    )
                    - means[column]
                )
                / scales[column]
                for column, (weight, value) in enumerate(zip(weights, row))
            )
        )
        for row in features
    ]


def read_training_data(path, target_column):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or target_column not in reader.fieldnames:
            raise ValueError(f"Input CSV must contain target column {target_column!r}")

        id_column = "FLIGHT_ID" if "FLIGHT_ID" in reader.fieldnames else None
        feature_columns = [
            column
            for column in reader.fieldnames
            if column not in {target_column, id_column}
        ]
        if not feature_columns:
            raise ValueError("Input CSV must contain at least one feature column")

        features = []
        labels = []
        row_ids = []
        for row_id, row in enumerate(reader):
            try:
                feature_row = [
                    float(row[column]) if row[column] not in (None, "") else None
                    for column in feature_columns
                ]
                label = int(row[target_column])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric value at input row {row_id + 2}") from error
            if label not in (0, 1):
                raise ValueError(f"Target must be binary at input row {row_id + 2}")
            features.append(feature_row)
            labels.append(label)
            row_ids.append(
                int(row[id_column]) if id_column and row[id_column] else row_id
            )

    if len(features) < 2 or len(set(labels)) != 2:
        raise ValueError("Input CSV must contain at least two rows and both target classes")
    return feature_columns, features, labels, row_ids


def append_metrics(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = []
    fieldnames = list(row)
    if path.exists() and path.stat().st_size:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_rows = list(reader)
            fieldnames = list(dict.fromkeys((reader.fieldnames or []) + fieldnames))

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerow(row)


def run(config_path=DEFAULT_CONFIG):
    config = load_config(config_path)
    seed = int(config["seed"])
    test_size = float(config["test_size"])
    epochs = int(config["epochs"])
    learning_rate = float(config["learning_rate"])
    threshold = float(config["threshold"])
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if epochs < 1 or learning_rate <= 0 or not 0 <= threshold <= 1:
        raise ValueError("epochs, learning_rate, and threshold must be valid positive settings")

    input_path = Path(config["input_csv"])
    source_path = Path(config.get("source_flights_csv", ""))
    feature_columns = config.get("features")
    run_id = uuid4().hex
    synthetic = not config.get("source_flights_csv")
    if synthetic:
        if not config.get("allow_synthetic", False):
            raise ValueError("Synthetic mode requires explicit opt-in")
        if input_path.exists():
            input_path = input_path.with_name(f"{input_path.stem}_{run_id}.csv")
    elif not source_path.is_file():
        raise FileNotFoundError(source_path)
    hash_path = input_path
    if not synthetic:
        if not feature_columns:
            raise ValueError("A feature list is required when using raw flights data")
        build_flight_smoke_csv(
            source_path, input_path, int(config["rows"]), feature_columns
        )
        hash_path = source_path
    else:
        ensure_smoke_csv(input_path, int(config["rows"]), seed)
    feature_columns, features, labels, row_ids = read_training_data(
        input_path, config.get("target_column", "IS_DELAYED")
    )

    indices = list(range(len(labels)))
    validate_features(feature_columns, synthetic=synthetic)
    random.Random(seed).shuffle(indices)
    test_count = max(1, min(len(indices) - 1, round(len(indices) * test_size)))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    x_train = [features[index] for index in train_indices]
    y_train = [labels[index] for index in train_indices]
    x_test = [features[index] for index in test_indices]
    y_test = [labels[index] for index in test_indices]

    started = time.perf_counter()
    model = fit_logistic_regression(x_train, y_train, epochs, learning_rate)
    train_time = time.perf_counter() - started
    probabilities = predict_probabilities(x_test, model)
    predictions = [int(probability >= threshold) for probability in probabilities]

    true_positive = sum(label == 1 and prediction == 1 for label, prediction in zip(y_test, predictions))
    false_positive = sum(label == 0 and prediction == 1 for label, prediction in zip(y_test, predictions))
    false_negative = sum(label == 1 and prediction == 0 for label, prediction in zip(y_test, predictions))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(label == prediction for label, prediction in zip(y_test, predictions)) / len(y_test)

    predictions_path = Path(config["predictions_path"])
    if predictions_path.exists():
        predictions_path = predictions_path.with_name(
            f"{predictions_path.stem}_{run_id}{predictions_path.suffix}"
        )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["row_id", "IS_DELAYED", "predicted_probability", "prediction"],
        )
        writer.writeheader()
        for index, label, probability, prediction in zip(
            test_indices, y_test, probabilities, predictions
        ):
            writer.writerow(
                {
                    "row_id": row_ids[index],
                    "IS_DELAYED": label,
                    "predicted_probability": f"{probability:.10f}",
                    "prediction": prediction,
                }
            )

    if sys.platform == "win32":
        peak_mb = psutil.Process().memory_info().peak_wset / 1024**2
    else:
        import resource
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024
        )
    row = {
        "run_id": run_id,
        "source": "synthetic" if synthetic else "flights",
        "config_sha256": sha256_file(Path(config_path)),
        "platform": platform.platform(),
        "threshold": threshold,
        "test_size_rows": test_count,
        "test_prevalence": sum(y_test) / test_count,
        "model": "phase0_smoke_logistic_regression",
        "config_file": str(config_path),
        "seed": seed,
        "data_size": len(features),
        "train_time_seconds": round(train_time, 6),
        "peak_ram_mb": round(peak_mb, 3),
        "AP": round(average_precision(y_test, probabilities), 6),
        "F1": round(f1, 6),
        "recall": round(recall, 6),
        "precision": round(precision, 6),
        "ROC_AUC": round(roc_auc(y_test, probabilities), 6),
        "accuracy": round(accuracy, 6),
        "raw_sha256": sha256_file(hash_path),
        "raw_data_path": str(hash_path),
        "predictions_path": str(predictions_path),
        "feature_columns": "|".join(feature_columns),
    }

    append_metrics(Path(config["output_csv"]), row)
    print(
        f"Phase 0 smoke: {len(features)} rows, AP={row['AP']:.6f}, "
        f"ROC-AUC={row['ROC_AUC']:.6f}, predictions={predictions_path}"
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
