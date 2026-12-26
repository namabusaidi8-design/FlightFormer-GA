"""Paired moving-block bootstrap over days, with p-values and Holm adjustment."""
import numpy as np

BINS = 8000


def tables(y, day, p, cut):
    """Per-day counts by score bin. Bins are fine enough to reproduce AP to about 1e-5."""
    _, code = np.unique(day, return_inverse=True)
    days = code.max() + 1
    edges = np.unique(np.quantile(p, np.linspace(0, 1, BINS + 1)[1:-1]))
    place = len(edges) - np.searchsorted(edges, p, side="right")  # 0 is the riskiest bin
    width = len(edges) + 1
    count = lambda w: np.bincount(code * width + place, w, days * width).reshape(days, width).astype(np.float64)
    flag = p >= cut
    return count(None), count(y.astype(np.float64)), np.bincount(code, flag & (y == 1), days), np.bincount(code, flag, days), np.bincount(code, y, days)


def values(table, w):
    n, tp, hit, flagged, positive = table
    a, b = np.cumsum(w @ n, axis=1), w @ tp
    seen = np.cumsum(b, axis=1)
    # Average the precision at the start and end of each bin.
    precision = (seen - b / 2) / np.maximum(a - (w @ n) / 2, 1e-12)
    return np.stack([(precision * b).sum(1) / seen[:, -1], 2 * (w @ hit) / (w @ flagged + w @ positive)])


def draws_for(days, block, draws, seed=42):
    rng, need = np.random.default_rng(seed), int(np.ceil(days / block))
    starts = rng.integers(0, days - block + 1, (draws, need))
    picks = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :days]
    w = np.zeros((draws, days))
    np.add.at(w, (np.arange(draws)[:, None], picks), 1)
    return w


def holm(p):
    order, out, top = np.argsort(p), np.empty(len(p)), 0.
    for i, j in enumerate(order):
        top = max(top, min(1., (len(p) - i) * p[j]))
        out[j] = top
    return out


def compare(y, day, scores, cuts, pairs, block=7, draws=5000):
    built = {k: tables(y, day, p, cuts[k]) for k, p in scores.items()}
    w, one = draws_for(len(np.unique(day)), block, draws), np.ones((1, len(np.unique(day))))
    boot = {k: np.concatenate([values(t, w[i:i + 250]) for i in range(0, draws, 250)], axis=1) for k, t in built.items()}
    point = {k: values(t, one)[:, 0] for k, t in built.items()}
    out = {}
    for m, metric in enumerate(("ap", "f1")):
        rows, ps = [], []
        for a, b in pairs:
            gain, d = point[a][m] - point[b][m], boot[a][m] - boot[b][m]
            ps.append((1 + (np.abs(d - d.mean()) >= abs(gain)).sum()) / (draws + 1))
            rows.append(dict(comparison=f"{a} - {b}", difference=float(gain), ci95=np.percentile(d, [2.5, 97.5]).tolist(), p=float(ps[-1])))
        for row, adjusted in zip(rows, holm(np.array(ps))):
            row["p_holm"] = float(adjusted)
        out[metric] = rows
    out["ap_intervals"] = {k: np.percentile(v[0], [2.5, 97.5]).tolist() for k, v in boot.items()}
    out["f1_intervals"] = {k: np.percentile(v[1], [2.5, 97.5]).tolist() for k, v in boot.items()}
    return out
