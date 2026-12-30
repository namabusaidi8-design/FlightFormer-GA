"""The standard baselines on October-December 2016, prepared exactly like the plain XGBoost of the final test.

    python -m src.richer_baselines

102 table and live inputs (99 for Logistic Regression: no route, airline-route or flight number), without the flights whose aircraft was swapped in later. Random Forest and Logistic
Regression train on a random 500,000 flights because of memory. Settings are those of the earlier study; thresholds come from October 2015.
The period had been scored for the main models before these two were added, so nothing was chosen here.
"""
import json
from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.pipeline import CATEGORIES
from src.richer import FOLDER, Richer
from src.richer_ablation import Quarter
from src.richer_final import PLAIN
from src.significance_blocks import compare
from src.two_hour_compare import MISSING, WORK, confusion, thresholds
from src.two_hour_final import logit, sigmoid


def main():
    data, q, cols = Richer(), Quarter("2016_4"), np.arange(PLAIN)
    y, held = q.meta["y"], data.october
    path, scores = WORK / "simple_baselines.npz", {}
    if path.exists():
        scores = dict(np.load(path))

    def score(name, f, step=100_000):
        scores[f"{name}_october"] = np.concatenate([f(data.rows(held[i:i + step], cols)) for i in range(0, len(held), step)])
        scores[f"{name}_last"] = np.concatenate([f(q.table(slice(i, i + step))[:, :PLAIN]) for i in range(0, q.n, step)])
        np.savez(path, **scores)
        print(name, "October AP", average_precision_score(data.y[held], scores[f"{name}_october"]), "Oct-Dec 2016 AP", average_precision_score(y, scores[f"{name}_last"]), flush=True)
    index = np.sort(np.random.default_rng(42).choice(data.fit, 500_000, replace=False))
    if "logistic_regression_last" not in scores or "random_forest_last" not in scores:
        X, target, names = data.rows(index, cols), data.y[index], data.columns[:PLAIN]
        small = [i for i, c in enumerate(names) if c in CATEGORIES and c not in ("ROUTE", "AIRLINE_ROUTE", "FLIGHT_NUMBER")]
        numeric = [i for i, c in enumerate(names) if c not in CATEGORIES]
        encoder, scaler = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(X[:, small]), StandardScaler()

        def dense(v):
            gap = v[:, numeric] == MISSING
            z = np.where(gap, 0, np.clip(v[:, numeric], -1e5, 1e5))
            return np.concatenate([np.sign(z) * np.log1p(np.abs(z)), z, gap], axis=1).astype(np.float32)
        scaler.fit(dense(X))
        design = lambda v: sparse.hstack([encoder.transform(v[:, small]), sparse.csr_matrix(np.clip(scaler.transform(dense(v)), -8, 8))], format="csr")
        if "logistic_regression_last" not in scores:
            started = perf_counter()
            linear = LogisticRegression(max_iter=300, C=.1).fit(design(X), target)
            scores["logistic_regression_seconds"] = perf_counter() - started
            score("logistic_regression", lambda v: linear.decision_function(design(v)))
        started = perf_counter()
        forest = RandomForestClassifier(200, max_depth=22, min_samples_leaf=10, max_features="sqrt", n_jobs=2, random_state=42).fit(X, target)
        scores["random_forest_seconds"] = perf_counter() - started
        score("random_forest", lambda v: logit(forest.predict_proba(v)[:, 1]))
        del forest, X
    old = np.load(WORK / "richer_scores_2016_4.npz")
    models, cuts = dict(fusion=old["new_fusion"].astype(float), xgboost=old["plain_xgboost"].astype(float)), json.loads((FOLDER / "october_december_2016.json").read_text())["thresholds"]
    cuts = dict(fusion=cuts["new_fusion"], xgboost=cuts["plain_xgboost"])
    for name in ("logistic_regression", "random_forest"):
        models[name], cuts[name] = scores[f"{name}_last"].astype(float), thresholds(data.y[held], scores[f"{name}_october"])["best_f1"]
    out = dict(models={}, tests=compare(y, q.meta["day"], models, cuts, [("fusion", n) for n in models if n != "fusion"], draws=2000))
    for name, s in models.items():
        p = np.clip(sigmoid(s), 1e-6, 1 - 1e-6)
        out["models"][name] = dict(ap=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)), log_loss=float(log_loss(y, p)), brier=float(brier_score_loss(y, p)), **confusion(y, s >= cuts[name]),
                                   **({"october_2015": float(average_precision_score(data.y[held], scores[f"{name}_october"])), "seconds": float(scores[f"{name}_seconds"]), "training_flights": len(index)} if f"{name}_october" in scores else {}))
        print(name, {k: round(100 * v, 2) for k, v in out["models"][name].items() if k in ("ap", "roc_auc", "precision", "recall", "f1", "accuracy")}, flush=True)
    for m in ("ap", "f1"):
        for r in out["tests"][m]:
            print(m, r["comparison"], f"{100 * r['difference']:+.2f}", [round(100 * v, 2) for v in r["ci95"]], f"Holm p {r['p_holm']:.4f}")
    (FOLDER / "simple_baselines.json").write_text(json.dumps(out, indent=2))
    print("BASELINES DONE", flush=True)


if __name__ == "__main__":
    main()
