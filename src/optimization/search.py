"""Search masks using July-August fitting and September scoring only."""
import hashlib
import platform
import random
import time

import deap
from deap import base, tools
import numpy as np
import polars as pl
import psutil
from sklearn.metrics import average_precision_score
import xgboost as xgb

from src.features.pipeline import FEATURES
from src.features.sanity import Encoder
from src.hybrid import Dataset, CONFIG, LOG, ROOT, digest, load, save, check_indices
from src.evaluation.harness import peak_mb


class Fitness(base.Fitness):
    weights = (1.,)


class Mask(list):
    def __init__(self, values):
        super().__init__(values)
        self.fitness = Fitness()


def objective(ap, selected, width, penalty):
    return ap - penalty * selected / width


def evolve(width, cfg, seed, evaluate):
    random.seed(seed)
    population = [Mask(random.choices([0, 1], k=width)) for _ in range(cfg["population"])]
    cache, history = {}, []
    hits = 0
    for generation in range(cfg["generations"]):
        for mask in population:
            if not any(mask):
                mask[random.randrange(width)] = 1
            key = "".join(map(str, mask))
            if key not in cache:
                ids = [i for i, bit in enumerate(mask) if bit]
                ap = evaluate(ids)
                cache[key] = (objective(ap, len(ids), width, cfg["penalty"]), ap)
            else:
                hits += 1
            mask.fitness.values = (cache[key][0],)
        winner = tools.selBest(population, 1)[0]
        bits = "".join(map(str, winner))
        fitness, ap = cache[bits]
        history.append(dict(generation=generation+1, fitness=fitness, ap=ap, count=sum(winner),
                            mask=bits, evaluations=len(cache), cache_hits=hits))
        print(generation+1, "fitness", round(fitness, 6), "selected", sum(winner), flush=True)
        if generation+1 == cfg["generations"]:
            break
        elite = tools.selBest(population, cfg["elite"])
        children = [Mask(m) for m in tools.selTournament(
            population, len(population)-len(elite), tournsize=cfg["tournament"])]
        for left, right in zip(children[::2], children[1::2]):
            if random.random() < cfg["crossover"]:
                tools.cxUniform(left, right, indpb=0.5)
        for child in children:
            tools.mutFlipBit(child, indpb=cfg["mutation"])
        population = elite + children
    return dict(indices=[i for i, bit in enumerate(winner) if bit], best_fitness=fitness,
                best_ap=ap, generations=history, cache_hits=hits, evaluations=len(cache))


def sample(ds):
    cfg = ds.cfg["ga"]
    rng = np.random.default_rng(ds.cfg["seed"])
    fit = np.sort(rng.choice(1021396, size=cfg["fit_rows"], replace=False))
    hold = np.sort(rng.choice(462871, size=cfg["score_rows"], replace=False))
    parts, matrices = [], []
    offset = 0
    for m in (7, 8, 9):
        raw = ds.frame(m, original=True)
        idx = hold if m == 9 else fit[(fit >= offset) & (fit < offset+len(raw))]-offset
        parts.append(raw[idx])
        offset += len(raw)
        _, z, nums = ds.frame(m)
        matrices.append(np.concatenate([z[idx], nums[idx]], axis=1))
        del z, nums, raw
    train, score = pl.concat(parts[:2]), parts[2]
    if set(train["MONTH"].unique()) != {7, 8} or set(score["MONTH"].unique()) != {9}:
        raise ValueError("Invalid GA sample")
    encoder = Encoder().fit(train.select(FEATURES))
    inputs = {"M6": (encoder.transform(train.select(FEATURES)), encoder.transform(score.select(FEATURES))),
              "M8": (np.concatenate(matrices[:2]), matrices[2])}
    id_hashes = [hashlib.sha256(f["FLIGHT_ID"].to_numpy().tobytes()).hexdigest() for f in (train, score)]
    return inputs, train["IS_DELAYED"].to_numpy(), score["IS_DELAYED"].to_numpy(), id_hashes


def evaluator(pair, y, target, ds, rounds):
    options = dict(tree_method="hist", max_depth=ds.cfg["ga"]["depth"], objective="binary:logistic",
                   scale_pos_weight=float((len(y)-y.sum())/y.sum()), seed=ds.cfg["seed"],
                   eta=0.1, nthread=ds.base["threads"])
    def evaluate(indices):
        train = xgb.DMatrix(np.ascontiguousarray(pair[0][:, indices]), label=y,
                            nthread=options["nthread"])
        model = xgb.train(options, train, num_boost_round=rounds)
        p = model.inplace_predict(np.ascontiguousarray(pair[1][:, indices]))
        return float(average_precision_score(target, p))
    return evaluate


def controls(seed, width, count, repeats):
    rng = np.random.default_rng(seed)
    return {f"M7-{i+1:02d}": sorted(rng.choice(width, size=count, replace=False).tolist())
            for i in range(repeats)}


def main():
    if (LOG/"masks.json").exists():
        raise FileExistsError("Search already complete")
    ds = Dataset()
    m5 = load(LOG/"M5.json")
    if (digest(m5["predictions_path"]) != m5["predictions_sha256"] or
            digest(ROOT/"M5.ubj") != load(LOG/"M5_october.json")["checkpoint"]):
        raise ValueError("M5 checkpoint required")
    start = time.perf_counter()
    cfg, seed = ds.cfg["ga"], ds.cfg["seed"]
    pairs, y, target, hashes = sample(ds)
    costs = {}
    for name, pair in pairs.items():
        trial = evaluator(pair, y, target, ds, cfg["rounds"])
        indices = list(range(0, pair[0].shape[1], 2))
        ts = time.perf_counter()
        ap = trial(indices)
        seconds = time.perf_counter()-ts
        costs[name] = dict(seconds=seconds, selected=len(indices), ap=ap,
                           projected=seconds*cfg["population"]*cfg["generations"])
    rounds = cfg["reduced_rounds"] if max(c["projected"] for c in costs.values()) > cfg["budget_seconds"] else cfg["rounds"]
    print("Benchmark", costs, "chosen rounds", rounds, flush=True)
    save(LOG/"benchmark.json", dict(costs=costs, rounds=rounds, sample_sha256=hashes))
    masks = {}
    for name, pair in pairs.items():
        ts = time.perf_counter()
        evaluate = evaluator(pair, y, target, ds, rounds)
        result = evolve(pair[0].shape[1], cfg, seed, evaluate)
        names = FEATURES if name=="M6" else ds.names
        check_indices(result["indices"], len(names))
        masks[name] = result["indices"]
        result.update(seconds=time.perf_counter()-ts, width=len(names), seed=seed, search_config=cfg,
                      actual_rounds=rounds, threads=ds.base["threads"], sample_sha256=hashes,
                      selected=[names[i] for i in result["indices"]], peak_mb=peak_mb(),
                      cpu=platform.processor(), logical_cpus=psutil.cpu_count(),
                      ram_bytes=psutil.virtual_memory().total, deap=deap.__version__, xgb=xgb.__version__)
        save(LOG/f"{name}_search.json", result)
    masks.update(controls(seed, len(ds.names), len(masks["M8"]), ds.cfg["repetitions"]))
    save(LOG/"masks.json", dict(config_sha256=digest(CONFIG), masks=masks, seed=seed,
                                elapsed_seconds=time.perf_counter()-start))


if __name__ == "__main__":
    main()
