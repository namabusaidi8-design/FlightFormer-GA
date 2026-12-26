"""April-June 2016: build inputs, then score the frozen models once. See VALIDATION_PLAN_APR_JUN_2016.md.

    python -m src.later_2016 build    # rebuilds March 2016 too and checks it matches
    python -m src.later_2016 check    # same scoring code on January-March, must give the published scores
    python -m src.later_2016 score    # once
    python -m src.later_2016 baselines    # adds Random Forest and Logistic Regression
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src import flightformer2 as ff
from src import fusion_study as study
from src import fusion_modes, roadmap, unseen_2016
from src.significance_blocks import compare
from src.two_hour_compare import OUT, WORK, confusion, thresholds
from src.two_hour_final import FINAL, logit, sigmoid

LATER, PART = Path("data/unseen_later"), "unseen_2016"  # PART is the name World uses for its newest period
RESULT = OUT / "fusion" / "april_june_2016.json"
PAIRS = [("fusion", "xgboost"), ("fusion", "lightgbm"), ("fusion", "xgboost_sequence"), ("fusion", "transformer"), ("fusion", "hybrid_ga"),
         ("fusion", "fusion_no_temporal"), ("adaptive_fusion", "fusion"), ("seven_models", "fusion"), ("fusion_no_aircraft", "xgboost_no_aircraft"), ("feature_fusion", "fusion")]


def run_transformer(name, tag="", kind=ff.Source):
    """All four outputs of a saved Transformer on the new period."""
    data, setting = kind("data/raw/flights.csv"), json.loads((OUT / f"flightformer2{tag}.json").read_text())["setting"]
    data.scale(study.fold_rows(data))
    data.temporal = setting["temporal"]
    model = ff.make_model(data, setting)
    model.load_state_dict(torch.load(WORK / name, weights_only=True))
    model.eval()
    study.swap_to_2016(data)
    return ff.score(model, data, np.arange(len(data.table))).astype(np.float64)


def score(args, check):
    if RESULT.exists() and not check:
        raise SystemExit("April-June 2016 was already scored. It is scored once.")
    torch.set_num_threads(2)
    study.NEW = unseen_2016.NEW if check else LATER
    world = study.World()
    meta, n = np.load(study.NEW / "meta.npz"), len(world.data.columns) - len(study.NAMES)
    every = np.arange(n + len(study.NAMES))

    def older(name):
        return dict(np.load(WORK / name))

    def booster(name, seed=42, cols=None, extra=None):
        cols = every if cols is None else cols
        x = world.rows(PART, cols) if extra is None else extra
        fit = np.load(WORK / f"fit_model_{name}_{seed}.npz")
        return dict(october=logit(fit["october"]), november_december=logit(fit["test"]),
                    **{PART: logit(xgb.Booster(model_file=WORK / f"fit_model_{name}_{seed}.ubj").inplace_predict(x))})

    def light(name, cols):
        model, fit = lgb.Booster(model_file=WORK / f"fit_model_{name}_42.txt"), np.load(WORK / f"fit_model_{name}_42.npz")
        return dict(october=logit(fit["october"]), november_december=logit(fit["test"]),
                    **{PART: logit(np.concatenate([model.predict(world.rows(PART, cols)[i:i + 200_000]) for i in range(0, len(meta["y"]), 200_000)]))})
    outputs = run_transformer("flightformer2_2.pt")
    old = lambda name: {k: v for k, v in older(name).items() if k in ("october", "november_december")}
    t = {42: old("scores_tf_main_42.npz") | {PART: outputs[:, 0]}, **{s: old(f"scores_tf_seed_{s}.npz") | {PART: run_transformer(f"tf_seed_{s}.pt")[:, 0]} for s in (43, 44)}}
    quiet = old("scores_tf_no_temporal.npz") | {PART: run_transformer("flightformer2_no_temporal_2.pt", "_no_temporal")[:, 0]}
    blind_t = old("scores_tf_no_aircraft_42.npz") | {PART: run_transformer("tf_no_aircraft_42.pt", kind=study.NoAircraft)[:, 0]}
    x = {s: booster("xgboost_sequence", s) for s in (42, 43, 44)}
    keep = np.array([not c.startswith(study.AIRCRAFT) for c in world.data.columns])
    mask = np.array(json.loads((FINAL / "ga_search.json").read_text())["mask"], dtype=bool)
    ga = np.concatenate([world.rows(PART, np.arange(n)), outputs.astype(np.float32)], axis=1)[:, mask]
    mean = lambda many: {p: np.mean([m[p] for m in many], axis=0) for p in study.SETS}
    light_sequence = light("lightgbm_sequence", every)
    models = dict(xgboost=booster("xgboost", cols=np.arange(n)), lightgbm=light("lightgbm", np.arange(n)), xgboost_sequence=x[42], lightgbm_sequence=light_sequence, transformer=t[42],
                  hybrid_ga=booster("hybrid_ga", extra=ga), fusion=study.blend(x[42], t[42]), fusion_no_temporal=study.blend(x[42], quiet),
                  fusion_seed_43=study.blend(x[43], t[43]), fusion_seed_44=study.blend(x[44], t[44]), three_seeds_each=study.blend(mean(x.values()), mean(t.values())),
                  seven_models=study.blend(mean([mean(x.values()), light_sequence]), mean(t.values())),
                  xgboost_no_aircraft=booster("xgboost_blind", cols=np.flatnonzero(keep & (every < n))))
    models["fusion_no_aircraft"] = study.blend(booster("xgboost_sequence_blind", cols=np.flatnonzero(keep)), blind_t)
    # The chosen gate and the feature-level model, as saved by src.fusion_modes.
    folder = fusion_modes.MODELS / "adaptive"
    gate, adaptive = json.loads((folder / "config.json").read_text()), {}
    net = fusion_modes.network(len(gate["input_mean"]), **gate["chosen"])
    net.load_state_dict(torch.load(folder / "gate.pt", weights_only=True))
    cols, scale = fusion_modes.gate_inputs(world), (np.array(gate["input_mean"]), np.array(gate["input_std"]))
    for p in study.SETS:
        w = fusion_modes.share(net, roadmap.context(world.rows(p, cols), x[42][p], t[42][p], scale)[0])
        adaptive[p] = w * t[42][p] + (1 - w) * x[42][p]
    models["adaptive_fusion"] = adaptive
    models["feature_fusion"] = old("scores_hybrid_feature.npz") | {PART: fusion_modes.score_feature(world, study.NEW, "unseen" if check else "later")}
    y, cuts, out = meta["y"], {k: thresholds(world.y["october"], v["october"])["best_f1"] for k, v in models.items()}, {}
    fine = ~meta["suspect"]
    for k, v in models.items():
        s, p = v[PART], np.clip(sigmoid(v[PART]), 1e-6, 1 - 1e-6)
        out[k] = dict(ap=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)), log_loss=float(log_loss(y, p)), brier=float(brier_score_loss(y, p)), **confusion(y, s >= cuts[k]),
                      without_suspects=dict(ap=float(average_precision_score(y[fine], s[fine])), **confusion(y[fine], s[fine] >= cuts[k])),
                      months={int(m): float(average_precision_score(y[meta["month"] == m], s[meta["month"] == m])) for m in np.unique(meta["month"])})
        print(f"{k:24s} AP {out[k]['ap']:.4f} AUC {out[k]['roc_auc']:.4f} P {out[k]['precision']:.4f} R {out[k]['recall']:.4f} F1 {out[k]['f1']:.4f} acc {out[k]['accuracy']:.4f}", flush=True)
    if check:
        published = json.loads((FINAL / "unseen.json").read_text())["unseen_2016"]["models"]
        gap = max(abs(out[k]["ap"] - published[k]["ap"]) for k in ("xgboost", "lightgbm", "xgboost_sequence", "transformer", "hybrid_ga", "fusion"))
        print("largest AP difference from the published scores", gap)
        assert gap < 5e-4
        for name, saved in (("adaptive_fusion", "adaptive"), ("feature_fusion", "feature")):
            again = np.load(WORK / f"scores_hybrid_{saved}.npz")[PART]
            # Rounding in the PCA step can move a few flights across a tree split, so compare the mean, not the maximum.
            print(name, "mean score difference from src.fusion_modes", np.abs(models[name][PART] - again).mean())
            assert np.abs(models[name][PART] - again).mean() < 1e-5
        return
    tests = compare(y, meta["day"], {k: v[PART] for k, v in models.items()}, cuts, PAIRS)
    RESULT.write_text(json.dumps(dict(rows=len(y), delayed=float(y.mean()), suspect_share=float(meta["suspect"].mean()), smallest_useful_gain=.005, models=out, significance=tests), indent=2))
    for m in ("ap", "f1"):
        for r in tests[m]:
            print(m, r["comparison"], f"{100 * r['difference']:+.2f}", [round(100 * v, 2) for v in r["ci95"]], f"Holm p {r['p_holm']:.4f}")


def simple_models():
    """Random Forest and Logistic Regression, refitted as before, added to the saved results (a separate run to save memory)."""
    study.NEW, study.write, models = LATER, lambda name, value: None, {}
    world = study.World()
    study.baselines(world, len(world.data.columns) - len(study.NAMES), models)
    out = json.loads(RESULT.read_text())
    fine = ~np.load(LATER / "meta.npz")["suspect"]
    for k, v in models.items():
        y, cut = world.y[PART], thresholds(world.y["october"], v["october"])["best_f1"]
        out["models"][k] = dict(ap=float(average_precision_score(y, v[PART])), roc_auc=float(roc_auc_score(y, v[PART])), **confusion(y, v[PART] >= cut),
                                without_suspects=dict(ap=float(average_precision_score(y[fine], v[PART][fine]))))
    RESULT.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "check", "score", "baselines"])
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--bts", default="data/raw/2016", help="folder with the six monthly zips, January-June 2016")
    args = parser.parse_args()
    if args.stage == "build":
        unseen_2016.build(args, months=(1, 2, 3, 4, 5, 6), first=426, since=(2016, 2, 26), save=LATER)
    elif args.stage == "baselines":
        simple_models()
    else:
        score(args, args.stage == "check")
