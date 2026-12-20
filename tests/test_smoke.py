from pathlib import Path
import csv

import pytest

from src.run_smoke import (
    average_precision,
    build_flight_smoke_csv,
    roc_auc,
    run,
    sha256_file,
)


def test_rank_metrics_handle_tied_scores():
    labels = [1, 0, 1, 0]
    probabilities = [0.9, 0.8, 0.8, 0.2]

    assert average_precision(labels, probabilities) == pytest.approx(5 / 6)
    assert roc_auc(labels, probabilities) == pytest.approx(0.875)


def test_flight_smoke_sample_cleans_target_and_uses_schedule_fields(tmp_path):
    raw_path = tmp_path / "flights.csv"
    output_path = tmp_path / "smoke.csv"
    raw_path.write_text(
        "CANCELLED,DEPARTURE_DELAY,DAY,DAY_OF_WEEK,SCHEDULED_DEPARTURE,"
        "SCHEDULED_ARRIVAL,SCHEDULED_TIME,DISTANCE\n"
        "0,0,1,4,700,900,120,500\n"
        "0,20,1,4,710,915,125,500\n"
        "1,45,1,4,720,930,130,600\n"
        "0,,1,4,730,945,135,600\n"
        "0,5,2,5,740,1000,140,700\n"
        "0,30,2,5,750,1015,145,700\n",
        encoding="utf-8",
    )

    build_flight_smoke_csv(
        raw_path,
        output_path,
        rows=4,
        feature_columns=[
            "DAY",
            "DAY_OF_WEEK",
            "SCHEDULED_DEPARTURE",
            "SCHEDULED_ARRIVAL",
            "SCHEDULED_TIME",
            "DISTANCE",
        ],
    )

    with output_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert [row["IS_DELAYED"] for row in rows] == ["0", "1", "0", "1"]
    assert "DEPARTURE_DELAY" not in rows[0]
    assert rows[0]["FLIGHT_ID"] == "0"


def test_sha256_reads_file_contents(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(b"flight sample\n")

    assert sha256_file(source) == (
        "51d8631651b99c201fa4314c2b35b3cdab8e30c783a8b0467b8933f57ff98bc9"
    )


def test_smoke_end_to_end(tmp_path):
    config_path = tmp_path / "smoke.yaml"
    raw_path = tmp_path / "smoke.csv"
    metrics_path = tmp_path / "runs.csv"
    predictions_path = tmp_path / "predictions.csv"
    config_path.write_text(
        "\n".join(
            [
                "seed: 42",
                "rows: 1000",
                "allow_synthetic: true",
                f"input_csv: {raw_path.as_posix()}",
                f"output_csv: {metrics_path.as_posix()}",
                f"predictions_path: {predictions_path.as_posix()}",
                "test_size: 0.2",
                "threshold: 0.5",
                "epochs: 100",
                "learning_rate: 0.1",
            ]
        ),
        encoding="utf-8",
    )

    row = run(str(config_path))

    assert raw_path.exists()
    with raw_path.open("r", newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 1000
    assert metrics_path.exists()
    assert predictions_path.exists()
    with predictions_path.open("r", newline="", encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 200
    assert len({prediction["predicted_probability"] for prediction in predictions}) > 1
    assert row["train_time_seconds"] > 0
    assert float(row["AP"]) > 0.5
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        metrics = list(csv.DictReader(handle))
    assert metrics[-1]["predictions_path"] == str(predictions_path)

    previous = predictions_path.read_bytes()
    rerun = run(str(config_path))
    assert rerun["predictions_path"] != str(predictions_path)
    assert previous == predictions_path.read_bytes()


def test_no_fallback_for_missing_real_source(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(Path("configs/smoke.yaml").read_text().replace(
        "data/raw/flights.csv", (tmp_path / "missing.csv").as_posix()))
    with pytest.raises(FileNotFoundError):
        run(str(config))


@pytest.mark.parametrize("column", ["DEPARTURE_DELAY", "IS_DELAYED", "TAIL_NUMBER",
                                    "FLIGHT_ID", "SPLIT", "UNKNOWN"])
def test_no_unsafe_features(column):
    from src.data.pipeline import validate_features
    with pytest.raises(ValueError):
        validate_features(["DAY", column])
