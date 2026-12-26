"""Remove aircraft information that could only come from a late swap, then retrain.

The data records the aircraft that flew. If its previous flight is scheduled to end less than
25 minutes before this departure (or after it), it cannot have been the planned aircraft, so
the swap itself reveals trouble. The same holds between earlier flights that had not left by
the cutoff. For such flights every aircraft input is hidden, and they are not used in training.

    python -m src.clean_aircraft prepare
    TWO_HOUR_WORK=data/two_hour_clean TWO_HOUR_OUT=results/two_hour_clean python -m src.flightformer2 train
    (the same with --no-temporal, then) python -m src.clean_aircraft run
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

SOURCE, CLEAN = Path("data/two_hour"), Path("data/two_hour_clean")
RESULTS = Path("results/two_hour_clean")
AIRCRAFT = ("TURNAROUND", "INBOUND_", "CHAIN_")
MINIMUM = 25


def suspects(legs, turnaround):
    """legs columns: exists, landed, left, overdue, known delay, hours before, ground time / 120, duration."""
    exists, moved = legs[:, :, 0] == 1, (legs[:, :, 1] == 1) | (legs[:, :, 2] == 1)
    short = exists & (legs[:, :, 6].astype(np.float32) * 120 < MINIMUM - .06)
    bad = short[:, 0] | (turnaround < MINIMUM)
    for i in range(1, legs.shape[1]):
        bad |= short[:, i] & exists[:, i - 1] & ~moved[:, i - 1]
    return bad


def redact(arrays, columns, live):
    """Hide every aircraft input of the suspect flights. Returns the mask."""
    bad = suspects(np.asarray(arrays["legs"]), np.asarray(arrays["tabular"][:, columns.index("TURNAROUND")]))
    for name, labels in (("tabular", columns), ("live", live)):
        for i, label in enumerate(labels):
            if label.startswith(AIRCRAFT):
                column = np.asarray(arrays[name][:, i]).copy()
                column[bad] = np.nan
                arrays[name][:, i] = column
    legs = np.asarray(arrays["legs"]).copy()
    legs[bad] = 0
    arrays["legs"][:] = legs
    return bad


def prepare():
    (RESULTS / "final").mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(exist_ok=True)
    for name in ("tabular", "live", "legs"):
        shutil.copy(SOURCE / f"{name}.npy", CLEAN)
    for name in ("hours.npy", "tokens.npy", "schema.json", "live.txt"):
        if not (CLEAN / name).exists():
            os.link(SOURCE / name, CLEAN / name)
    columns = json.loads((SOURCE / "schema.json").read_text())["columns"]
    arrays = {k: np.load(CLEAN / f"{k}.npy", mmap_mode="r+") for k in ("tabular", "live", "legs")}
    bad = redact(arrays, columns, (SOURCE / "live.txt").read_text().split("\n"))
    for a in arrays.values():
        a.flush()
    meta = dict(np.load(SOURCE / "meta.npz"))
    np.savez(CLEAN / "meta.npz", **meta, suspect=bad)
    shutil.copy("results/two_hour/flightformer2_search.json", RESULTS)
    test = meta["month"] >= 11
    summary = dict(share=float(bad.mean()), share_test=float(bad[test].mean()), delay_rate_test=float(meta["y"][test & bad].mean()), delay_rate_other=float(meta["y"][test & ~bad].mean()))
    (RESULTS / "suspects.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def run():
    from sklearn.metrics import average_precision_score

    from src.final_ablation import fit_lightgbm
    from src.improve_ga import random_like
    from src.sequence_control import SequenceData
    from src.two_hour_compare import RANDOM, SEEDS, WORK, fit_once
    from src.two_hour_final import FINAL, Data, Settings, genetic, logit
    assert WORK == CLEAN, "Set TWO_HOUR_WORK and TWO_HOUR_OUT"
    data = Data()
    n, yo = data.sizes[0], data.y[data.october]
    table, rates = [1] * n + [0] * 4, dict(crossover=.6, mutation=.06)
    chosen = genetic(data, Settings.params, FINAL / "ga_search.json", rates=rates)
    alone = genetic(data, Settings.params, FINAL / "ga_search_no_transformer.json", allowed=n, rates=rates)
    fits = {}
    for name, mask, seeds in (("xgboost", table, SEEDS), ("hybrid_ga", chosen["mask"], SEEDS), ("hybrid", [1] * (n + 4), SEEDS), ("xgboost_ga", alone["mask"], (42,)),
                              ("xgboost_no_aircraft", [int(bit and not c.startswith(AIRCRAFT)) for bit, c in zip(table, data.columns)], (42,))):
        for seed in seeds:
            fits[name, seed] = fit_once(data, f"model_{name}", mask, 0., seed, Settings)
    fit_once(Data("ff2_no_temporal.npy"), "model_hybrid_ga_no_temporal", chosen["mask"], 0., 42, Settings)
    sequence = SequenceData()
    for seed in SEEDS:
        fit_once(sequence, "model_xgboost_sequence", [1] * len(sequence.columns), 0., seed, Settings)
    fit_lightgbm(data, "model_lightgbm", table, 42)
    rng = np.random.default_rng(42)
    for name in RANDOM:
        fit_once(data, f"model_{name}", random_like(rng, chosen["mask"], data.sizes), 0., 42, Settings)
    score = np.asarray(data.parts[2][:, 0], dtype=np.float64)[data.october]
    mean = np.mean([logit(fits["hybrid_ga", s]["october"]) for s in SEEDS], axis=0)
    trials = {w: float(average_precision_score(yo, (1 - w) * mean + w * score)) for w in np.arange(0, 1.05, .1).round(1)}
    if not (FINAL / "comparison.json").exists():
        (FINAL / "comparison.json").write_text(json.dumps(dict(blend=dict(transformer_weight=float(max(trials, key=trials.get)), october_ap={str(k): v for k, v in trials.items()}), training_rows=len(data.fit)), indent=2))
    print("finished", flush=True)


if __name__ == "__main__":
    dict(prepare=prepare, run=run)[sys.argv[1]]()
