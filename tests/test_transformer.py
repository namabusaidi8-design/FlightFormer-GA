import numpy as np
import polars as pl
import pytest
import torch

from src.models.tabtransformer import CATS, NUMS, TabTransformer, encode, fit_preprocessor
from src.train_transformer import training_mask, prepare, restore
from src.export_transformer import Exporter, verify_arrays


def fixture():
    frame = pl.DataFrame({c: [1, 1, 2] for c in CATS+NUMS})
    return frame.with_columns(pl.Series("SCHEDULED_TIME", [100., 200., None]),
                              pl.Series("IS_DELAYED", [0, 1, 1]))


def test_june_holdout_boundary():
    frame = pl.DataFrame({"MONTH": [1, 6, 6, 7, 12], "DAY": [1, 23, 24, 1, 31]})
    assert frame.select(training_mask(24)).to_series().to_list() == [True, True, False, False, False]


def test_unknown_and_rare_share_reserved_token():
    frame = fixture()
    state, cats, nums, _ = prepare(lambda: iter([frame]), 3, 2)
    assert cats[:, 0].tolist() == [1, 1, 0]
    assert state["median"] == 150.
    assert torch.allclose(nums.mean(0), torch.zeros(len(NUMS)), atol=1e-5)
    changed = frame.with_columns(pl.lit(999).alias("MONTH"), pl.lit(0).alias("IS_DELAYED"))
    unseen, second = encode(changed, state)
    assert torch.count_nonzero(unseen[:, CATS.index("MONTH")]) == 0
    torch.testing.assert_close(second, nums)
    assert 999 not in state["vocab"]["MONTH"]


def test_checkpoint_embeddings_and_probabilities(tmp_path):
    torch.manual_seed(42)
    frame = fixture()
    state = fit_preprocessor(lambda: iter([frame]), 2)
    cfg = dict(architecture=dict(dim=16, heads=4, layers=2, dropout=0.1), batch_size=2)
    model = TabTransformer(state, **cfg["architecture"])
    cats, nums = encode(frame, state)
    logits = model(cats, nums)
    logits.mean().backward()
    assert model.columns.grad.abs().sum() > 0
    path = tmp_path / "test.pt"
    torch.save(dict(config=cfg, state=state, weights=model.state_dict()), path)
    frozen, fitted = restore(path, cfg)
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    adapter = Exporter(frozen, fitted)
    p = adapter.predict(frame, cfg)
    assert adapter.z.shape == (3, 144)
    np.testing.assert_allclose(p, model.eval()(cats, nums).sigmoid().detach().numpy(), atol=1e-6)
    ids = np.arange(3)
    verify_arrays(ids, adapter.z, adapter.numeric, ids, 144)
    with pytest.raises(ValueError):
        verify_arrays(ids, adapter.z, adapter.numeric, ids[::-1], 144)
    with pytest.raises(ValueError):
        verify_arrays(ids, adapter.z.astype(np.float32), adapter.numeric, ids, 144)
    adapter.z[0, 0] = np.inf
    with pytest.raises(ValueError):
        verify_arrays(ids, adapter.z, adapter.numeric, ids, 144)

def test_exported_cohort_when_available():
    from src.export_transformer import LOG, LOCK, RESULT, CHECKPOINT, load
    from src.evaluation.harness import Decision, select
    from src.features.schedule import digest
    from src.evaluate_baseline import validate_saved
    if not CHECKPOINT.exists():
        pytest.skip("Local M4 artifacts required")
    manifest = load(LOG/"embeddings.json")
    assert manifest["checkpoint_sha256"] == digest(CHECKPOINT)
    assert [r["month"] for r in manifest["files"]] == list(range(7, 13))
    assert sum(r["rows"] for r in manifest["files"]) == 2902518
    for row in manifest["files"]:
        assert digest(row["path"]) == row["sha256"]
    locked = load(LOCK)
    decision = Decision(**locked["decision"])
    valid = pl.read_parquet("results/predictions/phase4/validation.parquet")
    assert select(valid.with_columns(pl.lit("validation").alias("SPLIT")), valid["probability"]) == decision
    record = load(RESULT)
    assert digest(record["predictions_path"]) == record["predictions_sha256"]
    test = pl.read_parquet(record["predictions_path"])
    reference = pl.read_parquet("data/processed/flights.parquet", columns=["FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED"])
    reference = reference.filter(pl.col("MONTH") >= 11)
    assert test.select(reference.columns).equals(reference)
    validate_saved(test, reference["FLIGHT_ID"], decision)
