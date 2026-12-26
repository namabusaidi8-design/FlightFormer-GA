"""Score every frozen model on November-December 2015 and, once, on January-March 2016."""
import json

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src import flightformer2 as ff
from src.improve import LAG, OCTOBER_FIRST
from src.sequence_control import flat
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, OUT, SEEDS, WORK, best_f1, confusion
from src.two_hour_final import FINAL, Data, cuts_for, logit, sigmoid
from src.unseen_2016 import NEW

PAIRS = [("hybrid_ga", "xgboost"), ("hybrid_ga", "lightgbm"), ("hybrid_ga", "xgboost_ga"), ("hybrid_ga", "hybrid"),
         ("hybrid_ga", "hybrid_ga_no_temporal"), ("hybrid_ga", "transformer"), ("combined", "transformer"), ("combined", "hybrid_ga"),
         ("hybrid_ga", "xgboost_sequence"),
         ("fusion", "xgboost_sequence"), ("fusion", "transformer"), ("fusion", "hybrid_ga")]


def transformer_outputs(raw, tag=""):
    """The model trained to September 2015, applied to 2016 with its 2015 input scaling."""
    data = ff.Source(raw)
    setting = json.loads((OUT / f"flightformer2{tag}.json").read_text())["setting"]
    data.scale(np.flatnonzero((data.day <= OCTOBER_FIRST - LAG) & data.usable))
    data.temporal = setting["temporal"]
    model = ff.make_model(data, setting)
    model.load_state_dict(torch.load(WORK / f"flightformer2{tag}_2.pt", weights_only=True))
    model.eval()
    index = np.flatnonzero(data.month == 12)[:20_000]
    gap = np.abs(ff.score(model, data, index) - np.load(WORK / f"ff2{tag}.npy", mmap_mode="r")[index]).max()
    print("largest difference from saved December outputs", gap)
    if gap > 1e-2:
        raise ValueError("The frozen Transformer was not reproduced")
    data.table, data.live, data.cats = (np.load(NEW / f, mmap_mode="r") for f in ("tabular.npy", "live.npy", "tokens.npy"))
    data.sequences = [np.load(NEW / f, mmap_mode="r") for f in ("legs.npy", "hours.npy")]
    return ff.score(model, data, np.arange(len(data.table)))


def summary(y, scores, cuts, normal, trusted):
    out = {}
    for name, p in scores.items():
        out[name] = dict(ap=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)), log_loss=float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
                         points={k: confusion(y, p >= t) for k, t in cuts[name].items()},
                         without_suspects=dict(ap=float(average_precision_score(y[trusted], p[trusted])), **confusion(y[trusted], p[trusted] >= cuts[name]["best_f1"])),
                         normal_link=dict(ap=float(average_precision_score(y[normal], p[normal])), **confusion(y[normal], p[normal] >= cuts[name]["best_f1"])))
    return out


def complement(y, scores, cuts, inbound):
    """Do XGBoost and the Transformer make different mistakes, and does mixing them help?"""
    a, b = (scores[k] >= cuts[k]["best_f1"] for k in ("xgboost_sequence", "transformer"))
    late = y == 1
    groups = dict(landed=inbound[:, 0] == 1, not_landed=inbound[:, 0] == 0, no_link=np.isnan(inbound[:, 0]))
    models = ("xgboost", "xgboost_sequence", "transformer", "hybrid_ga", "fusion")
    return dict(caught_by_both=int((a & b & late).sum()), only_xgboost=int((a & ~b & late).sum()), only_transformer=int((~a & b & late).sum()), neither=int((~a & ~b & late).sum()),
                rank_correlation=float(np.corrcoef(np.argsort(np.argsort(scores["xgboost_sequence"])), np.argsort(np.argsort(scores["transformer"])))[0, 1]),
                ap_by_group={g: dict(share=float(k.mean()), delay_rate=float(y[k].mean()), **{m: float(average_precision_score(y[k], scores[m][k])) for m in models}) for g, k in groups.items()})


def score(args, only_2015=False, verify=False):
    """only_2015 reports November-December alone, using 2015 rows in place of the unseen ones."""
    result = FINAL / ("november_december.json" if only_2015 else "unseen.json")
    if result.exists() and not only_2015 and not verify:
        raise SystemExit("2016 was already scored. It is scored once.")
    torch.set_num_threads(2)
    data, chosen = Data(), json.loads((FINAL / "ga_search.json").read_text())
    alone = json.loads((FINAL / "ga_search_no_transformer.json").read_text())
    n, yo = data.sizes[0], data.y[data.october]
    blind = [int(not c.startswith(("TURNAROUND", "INBOUND_", "CHAIN_"))) for c in data.columns[:n]] + [0] * 4
    masks = dict(xgboost=[1] * n + [0] * 4, xgboost_ga=alone["mask"], hybrid=[1] * (n + 4), hybrid_ga=chosen["mask"], hybrid_ga_no_temporal=chosen["mask"], xgboost_no_aircraft=blind)
    if only_2015:
        some = np.flatnonzero(data.month == 12)[:1000]
        meta = dict(y=data.y[some], day=data.day[some], month=data.month[some])
        outputs = {tag: np.asarray(np.load(WORK / f"ff2{tag}.npy", mmap_mode="r")[some]) for tag in ("", "_no_temporal")}
        base = np.concatenate([np.asarray(data.parts[i][some]) for i in (0, 1)], axis=1)
    else:
        meta = np.load(NEW / "meta.npz")
        outputs = {tag: transformer_outputs(args.raw, tag) for tag in ("", "_no_temporal")}
        base = np.concatenate([np.load(NEW / "tabular.npy"), np.load(NEW / "live.npy")], axis=1)
    y, day = meta["y"], meta["day"]
    old, new, cuts = {}, {}, {}

    def inputs(name):
        z = outputs["_no_temporal" if name.endswith("no_temporal") else ""]
        return np.nan_to_num(np.concatenate([base, z], axis=1)[:, data.cols(masks[name])], nan=MISSING)

    members = {}
    for name in masks:
        x = inputs(name)
        for seed in SEEDS if name == "hybrid_ga" else (42,):
            fit = np.load(WORK / f"fit_model_{name}_{seed}.npz")
            p = xgb.Booster(model_file=WORK / f"fit_model_{name}_{seed}.ubj").inplace_predict(x)
            members[name, seed] = fit["october"], fit["test"], p
    del x
    # XGBoost with the sequences as plain columns.
    q = [np.load((WORK if only_2015 else NEW) / f, mmap_mode="r") for f in ("legs.npy", "hours.npy")]
    q = flat(*[np.asarray(v[some] if only_2015 else v) for v in q])
    fit = np.load(WORK / "fit_model_xgboost_sequence_42.npz")
    p = xgb.Booster(model_file=WORK / "fit_model_xgboost_sequence_42.ubj").inplace_predict(np.concatenate([np.nan_to_num(base, nan=MISSING), q], axis=1))
    members["xgboost_sequence", 42] = fit["october"], fit["test"], p
    fit = np.load(WORK / "fit_model_lightgbm_42.npz")
    p = lgb.Booster(model_file=WORK / "fit_model_lightgbm_42.txt").predict(np.nan_to_num(base, nan=MISSING))
    members["lightgbm", 42] = fit["october"], fit["test"], p
    saved = np.asarray(np.load(WORK / "ff2.npy", mmap_mode="r")[:, 0], dtype=np.float64)
    z = saved[data.october], saved[data.test], outputs[""][:, 0].astype(np.float64)
    members["transformer", 42] = tuple(sigmoid(v) for v in z)
    weight = json.loads((FINAL / "comparison.json").read_text())["blend"]["transformer_weight"]
    mixed = [np.mean([logit(members["hybrid_ga", s][i]) for s in SEEDS], axis=0) for i in range(3)]
    members["combined", 42] = tuple(sigmoid((1 - weight) * m + weight * v) for m, v in zip(mixed, z))
    members["average", 42] = tuple(sigmoid((logit(members["xgboost", 42][i]) + z[i]) / 2) for i in range(3))
    members["fusion", 42] = tuple(sigmoid((logit(members["xgboost_sequence", 42][i]) + z[i]) / 2) for i in range(3))
    for (name, seed), (october, test, unseen) in members.items():
        if only_2015 and name not in ("transformer", "combined", "average", "fusion"):
            # The stored models must give back their stored predictions.
            place = np.searchsorted(data.test, some)
            assert np.abs(test[place] - unseen).max() < 1e-4, name
        if seed == 42:
            cuts[name], old[name], new[name] = cuts_for(yo, october), test, unseen
    yt, table = data.y[data.test], data.parts[0]
    link, status = data.columns.index("TURNAROUND"), data.columns.index("INBOUND_ARRIVED")
    before = np.asarray(table[data.test])[:, [status, link]]
    after = base[:, [status, link]]
    if verify:  # thresholds are part of the frozen models, so use the published ones
        cuts = json.loads(result.read_text())["cutoffs"]
    f1_cuts = {k: v["best_f1"] for k, v in cuts.items()}
    out = dict(cutoffs=cuts, november_december=dict(
        rows=len(yt), delayed=float(yt.mean()), models=summary(yt, old, cuts, before[:, 1] >= 25, data.usable[data.test]),
        significance=compare(yt, data.day[data.test], old, f1_cuts, PAIRS), complement=complement(yt, old, cuts, before)))
    if not only_2015:
        months = {int(m): {k: float(average_precision_score(y[meta["month"] == m], p[meta["month"] == m])) for k, p in new.items()} for m in np.unique(meta["month"])}
        out["unseen_2016"] = dict(rows=len(y), delayed=float(y.mean()), models=summary(y, new, cuts, after[:, 1] >= 25, ~meta["suspect"]), months=months,
                                  normal_link_share=float((after[:, 1] >= 25).mean()), significance=compare(y, day, new, f1_cuts, PAIRS), complement=complement(y, new, cuts, after))
    if verify:
        saved, worst = json.loads(result.read_text()), 0.
        for part in ("november_december", "unseen_2016"):
            for name, m in out[part]["models"].items():
                a, b = m, saved[part]["models"][name]
                gap = max(abs(a["ap"] - b["ap"]), abs(a["points"]["best_f1"]["f1"] - b["points"]["best_f1"]["f1"]))
                worst = max(worst, gap)
                print(f"{part:18s} {name:24s} AP {a['ap']:.4f} (published {b['ap']:.4f})  F1 {a['points']['best_f1']['f1']:.4f} (published {b['points']['best_f1']['f1']:.4f})")
        print("largest difference", worst)
        if worst > .002:
            raise SystemExit("The published scores were not reproduced")
        print("PUBLISHED SCORES REPRODUCED")
        return
    result.write_text(json.dumps(out, indent=2))
    for part in [k for k in out if k != "cutoffs"]:
        print(part, out[part]["rows"], round(out[part]["delayed"], 4))
        for k, v in out[part]["models"].items():
            b = v["points"]["best_f1"]
            print(f"  {k:24s} AP {v['ap']:.4f} AUC {v['roc_auc']:.4f} P {b['precision']:.4f} R {b['recall']:.4f} F1 {b['f1']:.4f} acc {b['accuracy']:.4f}")
