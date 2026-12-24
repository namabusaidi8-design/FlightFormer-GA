"""Check the paired pilot grid and plot the three priority sweeps."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.sensitivity import CONFIG, ROOT, RUNS, grid, load, load_config, digest
from src.significance import TABLE
from src.explain import FIG, finish
from src.optimization.search import objective


def collect():
    cfg = load_config(CONFIG)
    for path, sha in load(ROOT/"sensitivity_design.json").items():
        if digest(path.replace(chr(92),"/"))!=sha:
            raise ValueError("Pilot design changed")
    base = load("results/metrics/phase5/M8_search.json")
    rows = []
    for seed,m,p in grid(cfg):
        r = load(RUNS/f"ga_{seed}_{m}_{p}.json")
        last = r["generations"][-1]
        mask = [i for i,c in enumerate(last["mask"]) if c=="1"]
        if ((r["seed"],r["mutation"],r["penalty"])!=(seed,m,p)
                or len(r["generations"])!=base["search_config"]["generations"]
                or r["rounds"]!=base["actual_rounds"] or r["sample_sha256"]!=base["sample_sha256"]
                or r["validation"]!=20000-cfg["score"] or r["refit"]!=80000
                or mask!=r["indices"] or r["selected"]!=len(mask)
                or not np.isclose(objective(last["ap"],len(mask),174,p),r["best_fitness"])):
            raise ValueError("Invalid GA record")
        for param,value,active in [("mutation",m,p==cfg["default_penalty"]),
                                   ("penalty",p,m==cfg["default_mutation"])]:
            if active:
                rows.append(dict(parameter=param,setting=value,seed=seed,AP=r["AP"],
                                 selected=r["selected"],seconds=r["seconds"],F1=None))
    for seed in cfg["seeds"]:
        for dim in cfg["dimensions"]:
            r = load(RUNS/f"dim_{dim}_{seed}.json")
            if ((r["seed"],r["dimension"],r["training"],r["validation"],r["epochs"],r["threshold"])
                    !=(seed,dim,100000,115922,3,.5)):
                raise ValueError("Invalid embedding pilot")
            rows.append(dict(parameter="dimension",setting=float(dim),seed=seed,AP=r["AP"],
                             selected=None,seconds=r["seconds"],F1=r["F1"]))
    return pl.DataFrame(rows)


def summary(rows):
    table = rows.group_by("parameter","setting").agg(pl.len().alias("runs"),
        pl.col("seed").n_unique().alias("seeds"),
        *[expr for k in ["AP","F1","selected","seconds"] for expr in
          (pl.col(k).mean().alias(k+"_mean"),pl.col(k).std(ddof=1).alias(k+"_sd"))]
    ).sort("parameter","setting")
    if table.height!=12 or table["seeds"].to_list()!=[3]*12 or table["runs"].to_list()!=[3]*12:
        raise ValueError("Incomplete grid")
    return table


def main():
    rows = collect()
    table = summary(rows)
    rows.write_csv(TABLE/"sensitivity_runs.csv")
    table.write_csv(TABLE/"sensitivity.csv")
    FIG.mkdir(exist_ok=True,parents=True)
    for param, metrics, label in [("mutation",["AP"],"Bit mutation probability"),
                                  ("penalty",["AP","selected"],"Feature penalty"),
                                  ("dimension",["F1"],"Embedding dimension")]:
        part = table.filter(pl.col("parameter")==param)
        fig, axes = plt.subplots(len(metrics),1,figsize=(8,3.8*len(metrics)),layout="constrained")
        x = part["setting"].to_numpy()
        for ax,k in zip(np.atleast_1d(axes),metrics):
            ax.errorbar(x,part[k+"_mean"].to_numpy(),yerr=part[k+"_sd"].to_numpy(),
                        color="#136870",capsize=5,marker="o",lw=2)
            ax.set_xticks(x,[f"{v:g}" for v in x])
            ax.set(xlabel=label,ylabel={"AP":"September holdout AP","selected":"Selected inputs",
                                        "F1":"Late June F1"}[k])
            ax.grid(axis="y",alpha=.2)
        fig.suptitle(label+"   |   Mean and sample SD for three seeds")
        finish(fig,"sensitivity_"+param)
    print(table.select("parameter","setting","AP_mean","AP_sd","F1_mean","F1_sd","selected_mean").rows())


if __name__=="__main__":
    main()
