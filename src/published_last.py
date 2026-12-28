"""The published models, unchanged, on October-December 2016, and where the retrained plain XGBoost differs from the published one.

    TWO_HOUR_WORK=data/two_hour_clean TWO_HOUR_OUT=results/two_hour_clean python -m src.published_last
"""
import json
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src import fusion_study as study
from src.later_2016 import run_transformer
from src.selective_fusion import table
from src.two_hour_compare import WORK, confusion, thresholds
from src.two_hour_final import logit

FOLDER, OUT = Path("data/unseen_final"), Path("results/two_hour_linked/richer/published_models_october_december_2016.json")


def main():
    torch.set_num_threads(2)
    parts, meta, linked = [np.load(FOLDER / f"{f}.npy", mmap_mode="r") for f in ("tabular", "live", "legs", "hours")], np.load(FOLDER / "meta.npz"), np.load("data/linked/2016_4/meta.npz")["suspect"]
    n, y, world = len(parts[0]), meta["y"], study.World()

    def trees(name, k=None):
        model = xgb.Booster(model_file=WORK / f"fit_model_{name}_42.ubj")
        return logit(np.concatenate([model.inplace_predict(table(parts, slice(i, i + 200_000))[:, :k]) for i in range(0, n, 200_000)]))
    x, plain = trees("xgboost_sequence"), trees("xgboost", 102)
    study.NEW = FOLDER
    t = run_transformer("flightformer2_2.pt")[:, 0]
    dev_x, dev_t = world.booster("model_xgboost_sequence")["october"], np.load(WORK / "scores_tf_main_42.npz")["october"]
    dev = dict(plain_xgboost=world.booster("model_xgboost")["october"], xgboost_sequence=dev_x, transformer=dev_t, fusion=(dev_x + dev_t) / 2)
    new, out = dict(plain_xgboost=plain, xgboost_sequence=x, transformer=t, fusion=(x + t) / 2), {}
    again = np.load("data/linked/2015/richer_scores_2016_4.npz")
    broken = linked & ~meta["suspect"]
    ap = lambda s, k: float(average_precision_score(y[k], s[k]))
    for name, s in new.items():
        out[name] = dict(ap=ap(s, slice(None)), **confusion(y, s >= thresholds(world.y["october"], dev[name])["best_f1"]), ap_visible_aircraft=ap(s, ~linked))
        print(name, {k: round(100 * v, 2) for k, v in out[name].items() if isinstance(v, float)})
    # Mean score per group of flights, published against retrained, on the log-odds scale.
    for name, a, b in (("plain_xgboost", plain, again["plain_xgboost"]), ("fusion", new["fusion"], again["current_fusion"])):
        out[name]["retrained"] = dict(ap=ap(b, slice(None)), ap_visible_aircraft=ap(b, ~linked), mean_score_late_swap=[float(a[meta["suspect"]].mean()), float(b[meta["suspect"]].mean())], mean_score_wrong_airport=[float(a[broken].mean()), float(b[broken].mean())],
                                      mean_score_other=[float(a[~linked].mean()), float(b[~linked].mean())])
        print(name, "published -> retrained", out[name]["retrained"])
    OUT.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
