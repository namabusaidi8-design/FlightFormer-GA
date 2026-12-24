"""Phase 7 sensitivity pilots. No October or final test rows."""
from contextlib import redirect_stdout
from io import StringIO
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

from src.hybrid import Dataset, load, save, digest, load_config
from src.optimization.search import sample, evaluator, evolve
from src import train_transformer as tt

ROOT = Path("results/metrics/phase7")
RUNS = ROOT/"sensitivity"
CONFIG = Path("configs/sensitivity.yaml")


def grid(cfg):
    for seed in cfg["seeds"]:
        for m in cfg["mutation"]:
            yield seed, m, cfg["default_penalty"]
        for p in cfg["penalty"]:
            if p != cfg["default_penalty"]:
                yield seed, cfg["default_mutation"], p


def dimensions(cfg):
    base = tt.init()
    frames, n, valid = tt.cohort(base, True)
    state, cats, nums, labels = tt.prepare(frames, n, base["min_frequency"])
    vc, vn = tt.encode(valid, state)
    y = valid["IS_DELAYED"].to_numpy()
    weight = torch.tensor(float((n-labels.sum())/labels.sum()), device=tt.DEVICE)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    batch = base["batch_size"]
    for seed in cfg["seeds"]:
        for dim in cfg["dimensions"]:
            path = RUNS/f"dim_{dim}_{seed}.json"
            if path.exists():
                continue
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            arch = dict(base["architecture"], dim=dim)
            model = tt.TabTransformer(state, **arch).to(tt.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=base["learning_rate"])
            start = time.perf_counter()
            for _ in range(base["pilot_epochs"]):
                model.train()
                for idx in torch.randperm(n, generator=rng).split(batch):
                    opt.zero_grad(set_to_none=True)
                    logits = model(cats[idx].to(tt.DEVICE), nums[idx].to(tt.DEVICE))
                    value = loss(logits, labels[idx].to(tt.DEVICE))
                    if not torch.isfinite(value):
                        raise ValueError("Non-finite pilot loss")
                    value.backward()
                    opt.step()
            prob = tt.scores(model, vc, vn, batch)
            result = dict(seed=seed, dimension=dim, AP=float(average_precision_score(y, prob)),
                          F1=float(f1_score(y, prob >= 0.5)), seconds=time.perf_counter()-start,
                          training=n, validation=len(y), epochs=base["pilot_epochs"], threshold=.5)
            save(path, result)
            print(path.name, result["F1"], flush=True)


def genetic(cfg):
    ds = Dataset()
    pairs, y, target, hashes = sample(ds)
    ref = load("results/metrics/phase5/M8_search.json")
    if hashes != ref["sample_sha256"] or ds.cfg["ga"] != ref["search_config"]:
        raise ValueError("Changed sample or GA")
    a, b = pairs["M8"]
    rng = np.random.default_rng(cfg["sampling_seed"])
    train = rng.permutation(len(a))[:cfg["fit"]]
    score, hold = np.split(rng.permutation(len(b)), [cfg["score"]])
    rounds = ref["actual_rounds"]
    candidate = evaluator((a[train], b[score]), y[train], target[score], ds, rounds)
    check = evaluator((a, b[hold]), y, target[hold], ds, rounds)
    for seed, mutation, penalty in grid(cfg):
        path = RUNS/f"ga_{seed}_{mutation}_{penalty}.json"
        if path.exists():
            continue
        settings = dict(ds.cfg["ga"], mutation=mutation, penalty=penalty)
        start = time.perf_counter()
        with redirect_stdout(StringIO()):
            result = evolve(a.shape[1], settings, seed, candidate)
        seconds = time.perf_counter()-start
        result.update(seed=seed, mutation=mutation, penalty=penalty, rounds=rounds,
                      selected=len(result["indices"]), seconds=seconds, sample_sha256=hashes,
                      AP=check(result["indices"]), validation=len(hold), refit=len(a))
        save(path, result)
        print(path.name, result["AP"], round(seconds,1), flush=True)


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    design = {str(p):digest(p) for p in [CONFIG, tt.CONFIG, "configs/hybrid.yaml",
                                        "results/metrics/phase5/M8_search.json"]}
    path = ROOT/"sensitivity_design.json"
    if path.exists() and load(path) != design:
        raise ValueError("Sensitivity design changed")
    save(path, design)
    dimensions(cfg)
    genetic(cfg)


if __name__ == "__main__":
    main()
