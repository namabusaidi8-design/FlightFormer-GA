"""Phase 7 paired inference and ablations from immutable predictions."""
from pathlib import Path
import numpy as np
import polars as pl
from scipy.special import logsumexp
from scipy.stats import binom

from src.evaluate_baseline import PRIMARY, FROZEN, validate_saved
from src.evaluation.harness import Decision, metrics
from src.hybrid import load_config, load, save, digest, LOG
from src.report_hybrid import verify

OUT = Path("results/metrics/phase7")
TABLE = Path("results/tables")
KEYS = ["FLIGHT_ID", "MONTH", "DAY", "IS_DELAYED"]


def weighted_ap(y, scores, days):
    """Sort once. Count all ties before taking precision at each positive."""
    order = np.argsort(-scores, kind="stable")
    s, d = scores[order], days[order]
    pos = np.flatnonzero(y[order])
    end = np.searchsorted(-s, -s[pos], side="right")-1
    last = np.r_[end[1:] != end[:-1], True]
    def ap(counts):
        w = counts[d]
        tp = w[pos].cumsum()[last]
        total = w.cumsum()[end[last]]
        precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total>0)
        return float((precision*np.diff(tp, prepend=0)).sum()/tp[-1])
    return ap


def mcnemar_log10(a,b):
    """Two-sided exact binomial test in log space, including extreme tails."""
    if a==b:
        return 0.
    log_tail = logsumexp(binom.logpmf(np.arange(min(a,b)+1),a+b,.5))
    return float(min(0., (np.log(2.)+log_tail)/np.log(10.)))


def paired(a, b, draws=2000, seed=42):
    if not a.select(KEYS).equals(b.select(KEYS)) or a["FLIGHT_ID"].n_unique()!=len(a):
        raise ValueError("Unpaired flights")
    y = a["IS_DELAYED"].to_numpy()
    date = a["MONTH"].to_numpy().astype(int)*100 + a["DAY"].to_numpy()
    unique, day = np.unique(date, return_inverse=True)
    n = len(unique)
    if n != 61 or np.bincount(day, weights=y).min()==0:
        raise ValueError("Expected 61 days with positives")
    base, hybrid = [weighted_ap(y, f["probability"].to_numpy(), day) for f in (a,b)]
    ones = np.ones(n, dtype=int)
    delta = hybrid(ones)-base(ones)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1/n), size=draws)
    values = np.array([hybrid(w)-base(w) for w in counts])
    p = (1+int((np.abs(values-delta)>=abs(delta)).sum()))/(draws+1)
    correct, other = [f["prediction"].to_numpy()==y for f in (a,b)]
    wins, losses = int((other & ~correct).sum()), int((correct & ~other).sum())
    result = dict(primary=PRIMARY, flights=len(y), days=n, draws=draws, seed=seed,
                  delta_ap=delta, relative=delta/base(ones), alpha=.05,
                  percentile_ci=np.quantile(values, [.025,.975]).tolist(), centered_p=p,
                  m8_only_correct=wins, baseline_only_correct=losses,
                  mcnemar_log10_p=mcnemar_log10(wins,losses))
    return result, values


def checked(row, choice):
    if digest(row["predictions_path"]) != row["predictions_sha256"]:
        raise ValueError("Changed predictions")
    f = pl.read_parquet(row["predictions_path"])
    validate_saved(f, f["FLIGHT_ID"], Decision(**choice))
    if row["seed"]!=42 or len(f)!=934540 or any(
            not np.isclose(row[k],v,atol=1e-12,rtol=0) for k,v in metrics(f).items()):
        raise ValueError("Invalid run")
    return f


def ablation(reference, baseline, params):
    tt = load("results/metrics/phase4/test.json")
    m4 = checked(tt, load("results/metrics/phase4/october.json")["decision"])
    if not m4.select(KEYS).equals(reference):
        raise ValueError("M4 cohort mismatch")
    export = load("results/metrics/phase4/embeddings.json")["total_seconds"]
    upstream = tt["train_time_seconds"] + export
    masks = load(LOG/"masks.json")["masks"]
    masks["M5"] = list(range(174))
    records = []
    def add(name, row, width, overhead):
        records.append(dict(model=name, features=width, **{k:row[k] for k in
                            ("AP","F1","recall","TP","FP","train_time_seconds")},
                            total_seconds=overhead+row["train_time_seconds"]))
    add("Matched XGBoost",baseline,43,0.)
    add("M4",tt,39,0.)
    for key, indices in sorted(masks.items()):
        row = verify(key, indices, reference, params)
        cost = 0 if key=="M6" else upstream
        if key in ("M6","M8"):
            cost += load(LOG/f"{key}_search.json")["seconds"]
        add(key,row,len(indices),cost)
    random = [r for r in records if r["model"].startswith("M7")]
    if len(random)!=10 or len({tuple(masks[r["model"]]) for r in random})!=10:
        raise ValueError("Expected ten distinct random controls")
    pl.DataFrame(records).write_csv(TABLE/"ablation_runs.csv")
    summary = [r for r in records if r not in random]
    for label, fn in [("mean",np.mean),("SD",lambda x: np.std(x,ddof=1)),("median",np.median)]:
        summary.append(dict(model="M7 "+label, **{k:float(fn([r[k] for r in random]))
                                                 for k in random[0] if k!="model"}))
    pl.DataFrame(summary).write_csv(TABLE/"ablation.csv")
    grid = pl.read_csv(TABLE/"scalability.csv").filter(pl.col("data_size")>1000000)
    if len(grid)!=4 or grid["seeds"].min()!=3:
        raise ValueError("Incomplete seed evidence")
    grid.select("model","data_size","seeds","AP_mean","AP_sd","F1_mean","F1_sd",
                "recall_mean","recall_sd").write_csv(TABLE/"main_seeds.csv")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    registry = load(FROZEN)
    if registry["primary"]!=PRIMARY:
        raise ValueError("Primary comparison changed")
    model = registry["models"]["xgboost_matched"]
    base = load("results/metrics/phase3/xgboost_matched_test.json")
    hybrid = load(LOG/"M8.json")
    a = checked(base, model["decision"])
    b = checked(hybrid, load(LOG/"M8_october.json")["decision"])
    ref = pl.read_parquet(load_config("configs/data.yaml")["processed_flights"],columns=KEYS)
    if not a.select(KEYS).equals(ref.filter(pl.col("MONTH")>=11)):
        raise ValueError("Final cohort changed")
    ablation(a.select(KEYS),base,model["params"])
    result, values = paired(a,b)
    if not np.isclose(result["delta_ap"],hybrid["AP"]-base["AP"],rtol=0,atol=1e-12):
        raise ValueError("Weighted AP differs from sklearn")
    result.update(delta_tp=hybrid["TP"]-base["TP"],delta_fp=hybrid["FP"]-base["FP"],
                  hashes=[base["predictions_sha256"],hybrid["predictions_sha256"]])
    pl.DataFrame({"delta_ap":values}).write_csv(TABLE/"bootstrap.csv")
    save(OUT/"significance.json",result)
    print(result)


if __name__=="__main__":
    main()
