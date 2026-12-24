"""TreeSHAP on paired test rows plus model-input permutation through M4 and M8."""
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.special import expit
from sklearn.metrics import average_precision_score
import xgboost as xgb

from src.export_transformer import Exporter, CHECKPOINT, init, restore, CATS, NUMS
from src.features.pipeline import FEATURES, CATEGORIES
from src.hybrid import Dataset, LOG, ROOT, load, save, digest
from src.significance import OUT, TABLE, KEYS

FIG = Path("results/figures/phase7")


def group(values, indices):
    names = [f"{CATS[i//16]} token" if i<144 else NUMS[i-144] for i in indices]
    labels = list(dict.fromkeys(names))
    return labels, np.column_stack([values[:,np.array(names)==name].sum(axis=1) for name in labels])


def contributions(model, x, expected):
    mat = xgb.DMatrix(x, nthread=4)
    phi = model.predict(mat, pred_contribs=True).astype(float)
    margin = model.predict(mat, output_margin=True)
    np.testing.assert_allclose(phi.sum(axis=1), margin, atol=2e-5, rtol=0)
    np.testing.assert_allclose(expit(margin), expected, atol=2e-7, rtol=0)
    return phi[:,:-1], phi[:,-1]


def finish(fig, name):
    fig.savefig(FIG/(name+".png"),dpi=145)
    plt.close(fig)


def plots(name, labels, values, bias, flight, x=None):
    score = np.abs(values).mean(axis=0)
    order = score.argsort()[::-1]
    pl.DataFrame(dict(feature=labels,mean_abs_shap=score)).sort(
        "mean_abs_shap",descending=True).write_csv(TABLE/f"{name}_importance.csv")
    top = order[:12][::-1]
    ticks = [labels[i] for i in top]
    fig, ax = plt.subplots(figsize=(9,5), layout="constrained")
    ax.barh(ticks,score[top],color="#177572")
    ax.set(title=f"{name}  |  Global importance", xlabel="Mean absolute contribution to log odds")
    finish(fig,name+"_importance")
    fig, ax = plt.subplots(figsize=(10,6),layout="constrained")
    rng = np.random.default_rng(42)
    for j,i in enumerate(top):
        options = dict(color="#156f79")
        if x is not None:
            low, high = np.percentile(x[:,i],[2,98])
            options = dict(c=np.clip((x[:,i]-low)/max(high-low,1e-10),0,1),cmap="coolwarm",vmin=0,vmax=1)
        points = ax.scatter(values[:,i],j+rng.uniform(-.28,.28,len(values)),s=4,alpha=.45,**options)
    if x is not None:
        fig.colorbar(points,ax=ax,label="Encoded value (scaled within input)",ticks=[0,1])
    ax.axvline(0,color="grey",lw=.8)
    ax.set_yticks(range(len(top)),ticks)
    ax.set(title=f"{name}  |  Contributions across sampled flights",xlabel="SHAP value (log odds)")
    finish(fig,name+"_summary")
    if x is not None:
        idx = next(i for i in order if labels[i] not in CATEGORIES)
        fig, ax = plt.subplots(figsize=(8,4.5),layout="constrained")
        ax.scatter(x[:,idx],values[:,idx],color="#15568c",alpha=.3,s=8)
        ax.set(xlabel=labels[idx],ylabel="SHAP value (log odds)",title="Matched XGBoost  |  Dependence")
        finish(fig,name+"_dependence")
    chosen = np.argsort(-np.abs(values[0]))[:8]
    shifts = np.r_[values[0,chosen],values[0].sum()-values[0,chosen].sum()]
    path = np.r_[bias[0],bias[0]+np.cumsum(shifts)]
    fig, ax = plt.subplots(figsize=(9,5),layout="constrained")
    for j,v in enumerate(shifts):
        ax.barh(j,v,left=path[j],color="#b65326" if v>0 else "#16668b")
        if j+1<len(shifts):
            ax.plot([path[j+1]]*2,[j+.4,j+.6],color="gray")
    ax.set_yticks(range(len(shifts)),[labels[i] for i in chosen]+["All other inputs"])
    ax.invert_yaxis()
    ax.set(title=f"{name}  |  Flight {flight}     Base {path[0]:.3f} to final {path[-1]:.3f}",
           xlabel="Log odds    /    orange increases the score, blue decreases it")
    finish(fig,name+"_waterfall")


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    ds = Dataset()
    cfg = init()
    registry = ds.matched
    lock = load(LOG/"M8_october.json")
    path = ROOT/"M8.ubj"
    for file, expected in [(registry["checkpoint"],registry["checkpoint_sha256"]),
                           (CHECKPOINT,ds.manifest["checkpoint_sha256"]),(path,lock["checkpoint"])]:
        if digest(file)!=expected:
            raise ValueError("Changed checkpoint")
    base = joblib.load(registry["checkpoint"])
    booster = xgb.Booster()
    booster.load_model(path)
    booster.set_param({"nthread":4})
    rng = np.random.default_rng(42)
    idx = rng.choice(934540,3000,replace=False)
    frame = pl.concat([ds.frame(m,True) for m in [11,12]])[idx]
    def reference(record):
        row = load(record)
        if digest(row["predictions_path"])!=row["predictions_sha256"]:
            raise ValueError("Changed probabilities")
        saved = pl.read_parquet(row["predictions_path"])[idx]
        if not frame.select(KEYS).equals(saved.select(KEYS)):
            raise ValueError("Unpaired sample")
        return saved["probability"].to_numpy()
    flight = int(frame["FLIGHT_ID"][0])
    x = base.encoder.transform(frame.select(FEATURES))
    values, bias = contributions(base.model,x,reference("results/metrics/phase3/xgboost_matched_test.json"))
    plots("matched",FEATURES,values,bias,flight,x)
    adapter = Exporter(*restore(CHECKPOINT,cfg))
    indices = lock["indices"]
    def transform(raw):
        adapter.predict(raw,cfg)
        return np.ascontiguousarray(np.concatenate([adapter.z,adapter.numeric],axis=1)[:,indices])
    raw = frame.select(CATS+NUMS)
    x = transform(raw)
    expected = reference(LOG/"M8.json")
    values,bias = contributions(booster,x,expected)
    labels, grouped = group(values,indices)
    np.testing.assert_allclose(grouped.sum(axis=1),values.sum(axis=1),atol=1e-10)
    plots("M8",labels,grouped,bias,flight)
    y = frame["IS_DELAYED"].to_numpy()
    original = average_precision_score(y,expected)
    rows = []
    start = time.perf_counter()
    for col in raw.columns:
        for repeat in range(3):
            shuffled = raw.with_columns(raw[col].gather(rng.permutation(len(raw))))
            prob = booster.inplace_predict(transform(shuffled))
            rows.append(dict(feature=col,repeat=repeat+1,drop=original-average_precision_score(y,prob)))
    seconds = time.perf_counter()-start
    changes = pl.DataFrame(rows)
    changes.write_csv(TABLE/"permutation_runs.csv")
    changes.group_by("feature").agg(pl.col("drop").mean().alias("mean_drop"),
        pl.col("drop").std().alias("sd")).sort("mean_drop",descending=True).write_csv(TABLE/"permutation.csv")
    info = dict(seed=42,rows=len(raw),waterfall_flight=flight,original_sample_ap=float(original),
                permutations=len(rows),seconds=seconds,positives=int(y.sum()),indices=indices)
    save(OUT/"explanations.json",info)
    print(seconds,original,flight)


if __name__=="__main__":
    main()
