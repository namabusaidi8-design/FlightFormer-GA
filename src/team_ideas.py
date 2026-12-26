"""Three team suggestions: averaged Transformer seeds, fusion on probabilities, LightGBM with sequences.

Judged on October 2015. The 2016 numbers are exploratory, because that period had already been scored.
"""
import lightgbm as lgb
import numpy as np

from src.final_ablation import fit_lightgbm
from src.fusion_study import SETS, World, blend, report, significance, write
from src.two_hour_compare import WORK
from src.two_hour_final import logit, sigmoid


def main():
    world = World()
    load = lambda n: {p: np.load(WORK / n)[p] for p in SETS}
    x = [world.booster("model_xgboost_sequence", s) for s in (42, 43, 44)]
    t = [load("scores_tf_main_42.npz"), load("scores_tf_seed_43.npz"), load("scores_tf_seed_44.npz")]
    mean = lambda many: {p: np.mean([m[p] for m in many], axis=0) for p in SETS}
    models = dict(fusion=blend(x[0], t[0]), three_transformers=blend(x[0], mean(t)), three_of_both=blend(mean(x), mean(t)))
    # Weighted average of probabilities, weight chosen on October AP.
    from sklearn.metrics import average_precision_score
    prob = lambda w: {p: logit((1 - w) * sigmoid(x[0][p]) + w * sigmoid(t[0][p])) for p in SETS}
    grid = [round(w, 2) for w in np.arange(0, 1.01, .05)]
    best = max(grid, key=lambda w: average_precision_score(world.y["october"], prob(w)["october"]))
    models["probability_fusion"] = prob(best)
    print("best probability weight on October", best, flush=True)
    show = lambda: [print(f"{k:28s}", {p: (round(100 * r["ap"], 2), round(100 * r["f1"], 2)) for p, r in report(world, v).items()}, flush=True) for k, v in models.items()]
    show()
    fit = fit_lightgbm(world.data, "model_lightgbm_sequence", [1] * len(world.data.columns), 42)
    model = lgb.Booster(model_file=WORK / "fit_model_lightgbm_sequence_42.txt")
    every = np.arange(len(world.data.columns))
    light = dict(october=logit(fit["october"]), november_december=logit(fit["test"]), unseen_2016=logit(np.concatenate([model.predict(world.rows("unseen_2016", every)[i:i + 200_000]) for i in range(0, len(world.y["unseen_2016"]), 200_000)])))
    models.update(lightgbm_sequence=light, lightgbm_fusion=blend(light, t[0]), xgb_lgb_transformers=blend(mean([mean(x), light]), mean(t)))
    show()
    write("team_ideas", dict(probability_weight=best, models={k: report(world, v) for k, v in models.items()},
                             tests=significance(world, models, [(k, "fusion") for k in ("three_transformers", "three_of_both", "probability_fusion", "lightgbm_fusion", "xgb_lgb_transformers")])))
    print("IDEAS DONE", flush=True)


if __name__ == "__main__":
    main()
