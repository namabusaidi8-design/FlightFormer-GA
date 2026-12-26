"""October AP and F1 by training size, with settings and GA columns held fixed."""
import json

import numpy as np
from sklearn.metrics import average_precision_score

from src.two_hour_compare import best_f1, fit_once
from src.two_hour_final import FINAL, Data, Settings


def main():
    data, out = Data(), []
    n, yo, rng = data.sizes[0], data.y[data.october], np.random.default_rng(42)
    masks = dict(xgboost=[1] * n + [0] * 4, hybrid=[1] * (n + 4), hybrid_ga=json.loads((FINAL / "ga_search.json").read_text())["mask"])
    for rows in (250_000, 1_000_000, 2_500_000, len(data.fit)):
        index = np.sort(rng.choice(data.fit, rows, replace=False))
        for name, mask in masks.items():
            saved = fit_once(data, f"model_{name}" if rows == len(data.fit) else f"size{rows}_{name}", mask, 0., 42, Settings, index)
            out.append(dict(model=name, rows=rows, october_ap=float(average_precision_score(yo, saved["october"])), october_f1=best_f1(yo, saved["october"])))
            print(out[-1], flush=True)
    (FINAL / "size_sensitivity.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
