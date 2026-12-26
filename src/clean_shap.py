"""SHAP contributions of the corrected XGBoost (with sequences) and FlightFormer-GA on October flights."""
import json

import numpy as np
import xgboost as xgb

from src.sequence_control import SequenceData
from src.two_hour_compare import WORK
from src.two_hour_final import FINAL, Data


def summarize(data, name, mask, size=8_000):
    cols = data.cols(mask)
    index = np.sort(np.random.default_rng(5).choice(data.october, size, replace=False))
    x = data.rows(index, cols)
    v = xgb.Booster(model_file=WORK / f"fit_model_{name}_42.ubj").predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
    rows = []
    for j in np.argsort(-np.abs(v).mean(0)):
        seen = x[:, j] > -9000
        way = np.corrcoef(x[seen, j], v[seen, j])[0, 1] if seen.sum() > 50 and x[seen, j].std() > 0 else float("nan")
        rows.append(dict(feature=data.columns[cols[j]], mean_abs=float(np.abs(v[:, j]).mean()), direction=None if np.isnan(way) else float(way)))
    return rows


def main():
    ga = json.loads((FINAL / "ga_search.json").read_text())["mask"]
    s = SequenceData()
    (FINAL / "shap.json").write_text(json.dumps(dict(xgboost_sequence=summarize(s, "xgboost_sequence", [1] * len(s.columns)), hybrid_ga=summarize(Data(), "hybrid_ga", ga)), indent=2))


if __name__ == "__main__":
    main()
