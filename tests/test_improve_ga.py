import json

import numpy as np
import polars as pl

from src import improve, improve_ga
from tests.test_improve import table


def test_periods_leave_a_gap():
    train, valid = improve.gapped_split(table())
    assert train["DAY_OF_YEAR"].max() <= improve.OCTOBER_FIRST - improve.LAG
    assert valid["DAY_OF_YEAR"].min() >= improve.OCTOBER_FIRST
    assert valid["DAY_OF_YEAR"].max() <= improve.NOVEMBER_FIRST - improve.LAG


def test_layout_drops_month_embedding():
    groups = improve_ga.layout(["A", "MONTH", "B"], ["n"], 4)
    assert [name for name, _ in groups["categorical"]] == ["A", "B"]
    assert groups["categorical"][1][1] == [8, 9, 10, 11]
    assert groups["month"][0][1] == [13, 14]


def test_random_masks_keep_the_same_shape():
    rng = np.random.default_rng(0)
    mask = improve_ga.random_like(rng, [1, 0, 0, 1, 1, 0], [3, 3])
    assert sum(mask[:3]) == 1 and sum(mask[3:]) == 2


def test_search_runs_on_stand_in_embeddings(tmp_path):
    frame = table(8000)
    features, out = tmp_path / "f.parquet", tmp_path / "out"
    frame.write_parquet(features)
    rng = np.random.default_rng(0)
    files = []
    for month in (7, 8, 9, 10):
        ids = frame.filter(pl.col("MONTH") == month)["FLIGHT_ID"].to_numpy()
        path = tmp_path / f"{month}.npz"
        np.savez(path, FLIGHT_ID=ids, contextual=rng.random((len(ids), 6), dtype=np.float32),
                 numeric=rng.random((len(ids), 3), dtype=np.float32))
        files.append(dict(month=month, path=str(path), sha256=""))
    manifest = tmp_path / "embeddings.json"
    manifest.write_text(json.dumps(dict(categorical=["A", "MONTH", "B"], numeric=["x", "y", "z"],
                                        contextual_width=6, files=files)))
    improve_ga.main(["--features", str(features), "--embeddings", str(manifest), "--out", str(out),
                     "--population", "4", "--generations", "2", "--search-rounds", "3",
                     "--max-rounds", "5", "--repeats", "2", "--no-verify"])
    saved = json.loads((out / "ga.json").read_text())
    ga, rand = saved["results"]["ga"], saved["results"]["random_search"]
    assert ga["columns"] == rand["columns"]
    assert "MONTH" not in saved["results"]["all_features"]["selected"]
