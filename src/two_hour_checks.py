"""Follow-up checks after src.two_hour_compare: GA without the Transformer, and aircraft assignment.

The first check reuses the table columns the GA chose, so it separates "fewer columns"
from "Transformer outputs". It was added after seeing the main results.
"""
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.two_hour_compare import OUT, SEEDS, Data, best_f1, bootstrap, confusion, fit_once, thresholds


class Args:
    rounds = 300


def main():
    data, ga = Data(), json.loads((OUT / "ga_search.json").read_text())
    summary = json.loads((OUT / "comparison.json").read_text())
    n = len(data.columns)
    mask = ga["mask"][:n] + [0] * (len(ga["mask"]) - n)
    power = summary["class_weight"]["trials"][summary["class_weight"]["chosen"]]["power"]
    yo, yt = data.y[data.october], data.y[data.test]
    out, saved = {}, {}
    for seed in SEEDS:
        fit = fit_once(data, "ga_table_only", mask, power, seed, Args)
        cuts = thresholds(yo, fit["october"])
        out[str(seed)] = dict(columns=sum(mask), fit_seconds=float(fit["seconds"]), october_ap=float(average_precision_score(yo, fit["october"])),
                              october_f1=best_f1(yo, fit["october"]), test_ap=float(average_precision_score(yt, fit["test"])),
                              test_roc_auc=float(roc_auc_score(yt, fit["test"])), test={k: confusion(yt, fit["test"] >= t) for k, t in cuts.items()})
        saved[seed] = (fit["test"], cuts["best_f1"])
    main_cut = summary["results"]["hybrid_ga"]["42"]["thresholds"]["best_f1"]
    main_p = np.load("data/two_hour/fit_hybrid_ga_42.npz")["test"]
    xgb_p = np.load("data/two_hour/fit_xgboost_42.npz")["test"]
    xgb_cut = summary["results"]["xgboost"]["42"]["thresholds"]["best_f1"]
    differences = bootstrap(yt, data.day[data.test], [("hybrid_ga", ("ga_table_only",)), ("ga_table_only", ("xgboost",))],
                            {"hybrid_ga": (main_p, main_cut), "ga_table_only": saved[42], "xgboost": (xgb_p, xgb_cut)}, 1000)
    # A schedule with under 25 minutes to turn a plane round, or no matching inbound flight,
    # can mean the aircraft was swapped. Leave those flights out and score the rest.
    gap = np.array(data.x[data.test][:, data.columns.index("TURNAROUND")])
    groups = {"all": np.ones(len(yt), bool), "normal_link": gap >= 25, "under_25_min": gap < 25, "no_link": np.isnan(gap)}
    assignment = {g: dict(share=float(k.mean()), delay_rate=float(yt[k].mean()), ap=float(average_precision_score(yt[k], main_p[k])),
                          **confusion(yt[k], main_p[k] >= main_cut)) for g, k in groups.items()}
    (OUT / "checks.json").write_text(json.dumps(dict(ga_table_only=out, differences=differences, aircraft_assignment=assignment), indent=2))


if __name__ == "__main__":
    main()
