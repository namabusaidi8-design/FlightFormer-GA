"""Improved genetic search over the Transformer features, judged on October only.

Run from the repository root (needs data/embeddings for July to October):
    python -m src.improve_ga

Changes from Phase 5: two chronological fitness windows with a gap, candidate settings
close to the final classifier, each 16-number category embedding kept or dropped as one
group, cyclical month instead of the unknown-month embedding, and random comparisons with
the same shape, including a random search with the same number of evaluations.
November-December is never read.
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

from src.evaluation.harness import peak_mb
from src.features.schedule import digest
from src.improve import LAG, NOVEMBER_FIRST, add_month_cycle
from src.optimization.search import evolve

EMBEDDINGS = Path("results/metrics/phase4/embeddings.json")
MANIFEST = Path("results/metrics/features_v1.json")
PARAMS = Path("results/metrics/phase3/xgboost_matched.json")
MONTH_FIRST = {8: 213, 9: 244, 10: 274}
WINDOWS = (((7,), 8), ((7, 8), 9))  # fit months, scored month


def layout(categorical, numeric, dim):
    """Column blocks of [embeddings, numeric, month sine, month cosine], one per gene."""
    groups = {"categorical": [], "numeric": [], "month": []}
    for i, name in enumerate(categorical):
        if name != "MONTH":  # months after June were never seen by the Transformer
            groups["categorical"].append((name, list(range(i * dim, (i + 1) * dim))))
    start = len(categorical) * dim
    for i, name in enumerate(numeric):
        groups["numeric"].append((name, [start + i]))
    end = start + len(numeric)
    groups["month"].append(("MONTH_CYCLE", [end, end + 1]))
    return groups


def load(args):
    manifest = json.loads(Path(args.embeddings).read_text())
    if args.verify and digest(args.features) != json.loads(MANIFEST.read_text())["sha256"]:
        raise ValueError("Feature table differs from the manifest. Run `git lfs pull`.")
    frame = add_month_cycle(pl.read_parquet(args.features, columns=[
        "FLIGHT_ID", "IS_DELAYED", "MONTH", "DAY_OF_YEAR"]))
    files = {f["month"]: f for f in manifest["files"]}
    months = {}
    for month in (7, 8, 9, 10):
        entry = files[month]
        if args.verify and digest(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Embedding file for month {month} differs. Run `git lfs pull`.")
        part = frame.filter(pl.col("MONTH") == month)
        with np.load(entry["path"], allow_pickle=False) as data:
            if not np.array_equal(data["FLIGHT_ID"], part["FLIGHT_ID"].to_numpy()):
                raise ValueError("Embedding ID mismatch")
            x = np.concatenate([data["contextual"].astype(np.float32), data["numeric"],
                                part.select("MONTH_SIN", "MONTH_COS").to_numpy()], axis=1)
        months[month] = (x, part["IS_DELAYED"].to_numpy(), part["DAY_OF_YEAR"].to_numpy())
    return months, layout(manifest["categorical"], manifest["numeric"],
                          manifest["contextual_width"] // len(manifest["categorical"]))


def stack(months, wanted, last_day):
    """Rows of the wanted months up to last_day."""
    keep = {m: months[m][2] <= last_day for m in wanted}
    return (np.concatenate([months[m][0][keep[m]] for m in wanted]),
            np.concatenate([months[m][1][keep[m]] for m in wanted]))


def sample(x, y, rows, rng):
    if len(y) <= rows:
        return x, y
    index = np.sort(rng.choice(len(y), rows, replace=False))
    return x[index], y[index]


def train_score(fit, score, columns, params, rounds):
    x, y = fit
    ratio = float((len(y) - y.sum()) / y.sum())
    data = xgb.QuantileDMatrix(np.ascontiguousarray(x[:, columns]), label=y)
    model = xgb.train(dict(params, scale_pos_weight=ratio), data, num_boost_round=rounds)
    predicted = model.inplace_predict(np.ascontiguousarray(score[0][:, columns]))
    return float(average_precision_score(score[1], predicted))


def random_like(rng, mask, sizes):
    """A random mask keeping the same number of genes of each kind, so the same width."""
    out, start = [], 0
    for size in sizes:
        chosen = sum(mask[start:start + size])
        part = np.zeros(size, dtype=int)
        part[rng.choice(size, chosen, replace=False)] = 1
        out.extend(part.tolist())
        start += size
    return out


def run(args):
    out = Path(args.out)
    if (out / "ga.json").exists():
        raise SystemExit(f"{out}/ga.json exists. Use a new --out folder.")
    out.mkdir(parents=True, exist_ok=True)
    months, groups = load(args)
    genes = [g for kind in groups.values() for g in kind]
    sizes = [len(kind) for kind in groups.values()]
    total = sum(len(columns) for _, columns in genes)
    columns_of = lambda mask: [c for bit, (_, cols) in zip(mask, genes) if bit for c in cols]

    final = dict(json.loads(PARAMS.read_text())["params"])
    final_rounds = min(final.pop("rounds"), args.max_rounds)
    final.update(objective="binary:logistic", seed=args.seed, nthread=os.cpu_count())
    search_rounds = min(args.search_rounds, final_rounds)
    # Fewer trees with a proportionally larger step, to resemble the final model.
    candidate = dict(final, eta=final["eta"] * final_rounds / search_rounds)

    rng = np.random.default_rng(args.seed)
    windows = []
    for fit_months, scored in WINDOWS:
        fit = stack(months, fit_months, MONTH_FIRST[scored] - LAG)
        score = stack(months, (scored,), 366)
        windows.append((sample(*fit, args.fit_rows, rng), sample(*score, args.score_rows, rng)))

    seen = {}

    def fitness(mask):
        key = tuple(mask)
        if key not in seen:
            columns = columns_of(mask)
            ap = np.mean([train_score(f, s, columns, candidate, search_rounds)
                          for f, s in windows])
            seen[key] = float(ap - args.penalty * len(columns) / total)
        return seen[key]

    def evaluate(indices):
        return fitness([int(i in set(indices)) for i in range(len(genes))])

    started = perf_counter()
    cfg = dict(population=args.population, generations=args.generations, tournament=3,
               crossover=0.8, mutation=0.05, elite=2, penalty=0.0)
    searched = evolve(len(genes), cfg, args.seed, evaluate)
    ga_seconds = perf_counter() - started
    ga_mask = [int(i in set(searched["indices"])) for i in range(len(genes))]

    # Random search: the same number of evaluations and the same shape as the GA winner.
    started = perf_counter()
    tries = [random_like(rng, ga_mask, sizes) for _ in range(searched["evaluations"])]
    random_best = max(tries, key=fitness)
    random_seconds = perf_counter() - started

    masks = {"ga": ga_mask, "random_search": random_best, "all_features": [1] * len(genes)}
    masks.update({f"random_{i:02d}": random_like(rng, ga_mask, sizes)
                  for i in range(1, args.repeats + 1)})

    fit = stack(months, (7, 8, 9), MONTH_FIRST[10] - LAG)
    october = stack(months, (10,), NOVEMBER_FIRST - LAG)
    results = {}
    for name, mask in masks.items():
        columns = columns_of(mask)
        started = perf_counter()
        ap = train_score(fit, october, columns, final, final_rounds)
        results[name] = dict(october_ap=ap, columns=len(columns),
                             fit_and_score_seconds=perf_counter() - started,
                             selected=[n for bit, (n, _) in zip(mask, genes) if bit])
        print(f"{name:14s} columns={len(columns):4d} October AP={ap:.4f}", flush=True)
    plain = [v["october_ap"] for k, v in results.items()
             if k.startswith("random_") and k != "random_search"]
    summary = dict(results=results, mean_random_ap=float(np.mean(plain)),
                   random_beating_ga=sum(a > results["ga"]["october_ap"] for a in plain),
                   ga_search_seconds=ga_seconds, random_search_seconds=random_seconds,
                   evaluations=searched["evaluations"], process_peak_mb=peak_mb(),
                   settings={k: v for k, v in vars(args).items()},
                   note="Development data only. October was not used by the search.")
    (out / "ga.json").write_text(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--embeddings", default=str(EMBEDDINGS))
    parser.add_argument("--out", default="results/improved_ga")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--penalty", type=float, default=0.005)
    parser.add_argument("--search-rounds", type=int, default=100)
    parser.add_argument("--max-rounds", type=int, default=2000)
    parser.add_argument("--fit-rows", type=int, default=150_000)
    parser.add_argument("--score-rows", type=int, default=75_000)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--no-verify", dest="verify", action="store_false",
                        help="skip the hash checks (stand-in data only)")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
