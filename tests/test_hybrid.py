import numpy as np
import pytest

from src.hybrid import aligned, check_indices, CONFIG, LOG, load_config, load
from src.optimization.search import controls, evolve, objective


def test_fitness_penalty_and_cache():
    assert objective(0.2, 20, 100, 0.02) == pytest.approx(0.196)
    cfg = dict(load_config(CONFIG)["ga"], population=6, generations=4, crossover=0, mutation=0)
    calls = []

    def evaluate(indices):
        calls.append(tuple(indices))
        return 0.1 + 0.01 * len(indices)

    result = evolve(6, cfg, 42, evaluate)
    assert result["evaluations"] == len(calls) == len(set(calls))
    assert result["cache_hits"] + result["evaluations"] == 24
    assert result["cache_hits"] >= 18
    trace = [row["fitness"] for row in result["generations"]]
    assert trace == sorted(trace)
    assert evolve(6, cfg, 42, evaluate) == result


def test_nonempty_chromosomes():
    cfg = dict(load_config(CONFIG)["ga"], population=8, generations=3, mutation=1)
    result = evolve(1, cfg, 42, lambda columns: float(columns == [0]))
    assert result["indices"] == [0]
    assert result["evaluations"] == 1


@pytest.mark.parametrize("mask", [[], [1, 1], [2, 1], [-1], [174]])
def test_invalid_indices(mask):
    with pytest.raises(ValueError):
        check_indices(mask, 174)


def test_embedding_alignment():
    ids = np.arange(100)
    aligned(ids, ids.copy())
    with pytest.raises(ValueError):
        aligned(ids[::-1], ids)


def test_size_matched_controls():
    subsets = controls(42, 174, 77, 10)
    assert subsets == controls(42, 174, 77, 10)
    assert len({tuple(indices) for indices in subsets.values()}) == 10
    for indices in subsets.values():
        assert len(indices) == 77
        check_indices(indices, 174)


@pytest.mark.skipif(not (LOG/"masks.json").is_file(), reason="Requires completed searches")
def test_search_masks():
    from src.report_hybrid import audit_search
    masks = load(LOG/"masks.json")["masks"]
    for key, width in [("M6", 43), ("M8", 174)]:
        check_indices(masks[key], width)
        audit_search(key, masks[key])
    assert len([k for k in masks if k.startswith("M7-")]) == 10
    assert all(len(mask) == len(masks["M8"]) for k, mask in masks.items() if k.startswith("M7-"))
