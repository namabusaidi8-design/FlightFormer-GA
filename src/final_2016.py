"""July-September 2016: build inputs, then score the frozen models and routing rules once. See VALIDATION_PLAN_JUL_SEP_2016.md.

    python -m src.final_2016 build    # rebuilds June 2016 too and checks it matches
    python -m src.final_2016 check    # same scoring code on April-June, must give the published scores
    python -m src.final_2016 score    # once
    python -m src.final_2016 verify   # the same per-flight scores as the official run
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from src import evidence, unseen_2016
from src import fusion_study as study
from src.later_2016 import LATER, run_transformer
from src.sequence_control import flat
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, OUT, WORK, confusion, thresholds
from src.two_hour_final import FINAL, logit

LAST, RESULT, PART = Path("data/unseen_last"), OUT / "evidence" / "july_september_2016.json", "unseen_2016"
PAIRS = [("fusion", "xgboost"), ("fusion", "xgboost_sequence"), ("fusion", "transformer"), ("fusion", "hybrid_ga"), ("selective_bands_50", "fusion"),
         ("selective_bands_50", "selective_distance_50"), ("selective_bands_10", "selective_distance_10")]


def score(check, verify=False):
    """check: April-June against the published table. verify: July-September against the per-flight scores saved in the one official run."""
    if RESULT.exists() and not (check or verify):
        raise SystemExit("July-September 2016 was already scored. It is scored once.")
    study.NEW = LATER if check else LAST
    world, meta = study.World(), np.load(study.NEW / "meta.npz")
    n, y, day = len(world.data.columns) - len(study.NAMES), meta["y"], meta["day"]
    every, plain, rows = np.arange(n + len(study.NAMES)), np.arange(n), range(0, len(y), 200_000)
    outputs = run_transformer("flightformer2_2.pt")
    mask = np.array(json.loads((FINAL / "ga_search.json").read_text())["mask"], dtype=bool)
    october = lambda name: logit(np.load(WORK / f"fit_model_{name}_42.npz")["october"])
    parts = [np.load(study.NEW / f"{f}.npy", mmap_mode="r") for f in ("tabular", "live", "legs", "hours")]

    def inputs(i, cols):
        """One batch, read from disk, with only the arrays its columns need."""
        some = parts if cols[-1] >= n else parts[:2]
        cut = [np.asarray(p[i:i + 200_000]) for p in some]
        batch = [np.nan_to_num(c, nan=MISSING) for c in cut[:2]] + ([flat(*cut[2:])] if len(cut) > 2 else [])
        batch = np.concatenate(batch, axis=1).astype(np.float32)
        return batch if len(cols) == batch.shape[1] else batch[:, cols]

    def trees(name, make):
        model = xgb.Booster(model_file=WORK / f"fit_model_{name}_42.ubj")
        return logit(np.concatenate([model.inplace_predict(make(i)) for i in rows]))
    light = lgb.Booster(model_file=WORK / "fit_model_lightgbm_42.txt")
    old = {k: v["october"] for k, v in (("x", dict(np.load(WORK / "scores_model_xgboost_sequence_42.npz"))), ("t", dict(np.load(WORK / "scores_tf_main_42.npz"))))}
    x = trees("xgboost_sequence", lambda i: inputs(i, every))
    t = outputs[:, 0]
    new = dict(xgboost=trees("xgboost", lambda i: inputs(i, plain)), lightgbm=logit(np.concatenate([light.predict(inputs(i, plain)) for i in rows])), xgboost_sequence=x, transformer=t,
               hybrid_ga=trees("hybrid_ga", lambda i: np.concatenate([inputs(i, plain), outputs[i:i + 200_000].astype(np.float32)], axis=1)[:, mask]), fusion=(x + t) / 2)
    if verify:
        saved = np.load(WORK / "scores_july_september.npz")
        gaps = {k: float(np.abs(v - saved[k]).max()) for k, v in new.items()}
        print("largest score difference from the official run", gaps)
        assert np.array_equal(saved["y"], y) and max(gaps.values()) < 1e-3
        return
    dev = dict(xgboost=october("xgboost"), lightgbm=october("lightgbm"), xgboost_sequence=old["x"], transformer=old["t"], hybrid_ga=october("hybrid_ga"), fusion=(old["x"] + old["t"]) / 2)
    rules = evidence.frozen_rules(dict(october=old["x"]), dict(october=old["t"]), world.y, world.day)
    routed = {}
    for kind, rule in rules.items():
        for budget in (10, 20, 30, 50):
            name = f"selective_{kind}_{budget}"
            k = rule.pick(x, budget)
            routed[name], new[name] = float(k.mean()), np.where(k, new["fusion"], x)
            dev[name] = np.where(rule.pick(old["x"], budget), dev["fusion"], old["x"])
    cuts = {k: thresholds(world.y["october"], v)["best_f1"] for k, v in dev.items()}
    fine, out = ~meta["suspect"], {}
    for k, v in new.items():
        out[k] = dict(ap=float(average_precision_score(y, v)), roc_auc=float(roc_auc_score(y, v)), **confusion(y, v >= cuts[k]), without_suspects_ap=float(average_precision_score(y[fine], v[fine])),
                      months={int(m): float(average_precision_score(y[meta["month"] == m], v[meta["month"] == m])) for m in np.unique(meta["month"])}, **(dict(share_routed=routed[k]) if k in routed else {}))
        print(f"{k:24s} AP {out[k]['ap']:.4f} AUC {out[k]['roc_auc']:.4f} P {out[k]['precision']:.4f} R {out[k]['recall']:.4f} F1 {out[k]['f1']:.4f} acc {out[k]['accuracy']:.4f}", routed.get(k, ""), flush=True)
    if check:
        published = json.loads((OUT / "fusion" / "april_june_2016.json").read_text())["models"]
        gap = {k: max(abs(out[k][m] - published[k][m]) for m in ("ap", "f1")) for k in dev if k in published}
        print("largest AP or F1 difference from the published scores", gap)
        assert max(gap.values()) < 1e-4 and len(gap) == 6
        return
    random = {}
    for budget in (10, 50):
        k, runs = int(round(routed[f"selective_bands_{budget}"] * len(y))), []
        for seed in range(10):
            pick = np.random.default_rng(seed).permutation(len(y)) < k
            runs.append(float(average_precision_score(y, np.where(pick, new["fusion"], x))))
        random[budget] = dict(ap_mean=float(np.mean(runs)), ap_sd=float(np.std(runs, ddof=1)))
    tests = compare(y, day, new, cuts, PAIRS)
    np.savez_compressed(WORK / "scores_july_september.npz", y=y, day=day, **{k: v.astype(np.float32) for k, v in new.items()})
    equivalent = next(r for r in tests["ap"] if r["comparison"] == "selective_bands_50 - fusion")["ci95"][0] > -.001
    RESULT.write_text(json.dumps(dict(rows=len(y), delayed=float(y.mean()), suspect_share=float(meta["suspect"].mean()), models=out, random_routing=random, selective_equivalent=bool(equivalent),
                                      disagreement=evidence.four_groups(y, x, t, new["fusion"], {k: cuts[v] for k, v in (("xgboost", "xgboost_sequence"), ("transformer", "transformer"), ("fusion", "fusion"))}),
                                      significance=tests), indent=2))
    for m in ("ap", "f1"):
        for r in tests[m]:
            print(m, r["comparison"], f"{100 * r['difference']:+.3f}", [round(100 * v, 3) for v in r["ci95"]], f"Holm p {r['p_holm']:.4f}")
    print("random", random, "equivalent", equivalent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "check", "score", "verify"])
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--bts", default="data/raw/2016", help="folder with the nine monthly zips, January-September 2016")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "build":
        unseen_2016.build(args, months=tuple(range(1, 10)), first=518, since=(2016, 5, 28), save=LAST, before=LATER, overlap=6)
    else:
        score(args.stage == "check", args.stage == "verify")
