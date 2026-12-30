"""Draw the report figures from the saved results (no data or training needed).

    python -m src.make_figures      writes PNG and PDF to results/figures/two_hour
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FINAL, OUT = Path("results/two_hour_clean/final"), Path("results/figures/two_hour")
STUDY, RICHER = Path("results/two_hour_clean/fusion"), Path("results/two_hour_linked/richer")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, SOFT, GRID, GRAY = "#191919", "#5c5c5c", "#e4e4e4", "#b5b5b5"
WIDE = 7.16  # IEEE two-column width in inches
load = lambda p: json.loads(Path(p).read_text())
NAMES = dict(fusion="FlightFormer-Fusion", combined="FlightFormer-GA + Transformer", transformer="FT-Transformer", xgboost_sequence="XGBoost + sequences", hybrid="Stacked hybrid (no GA)",
             hybrid_ga="FlightFormer-GA", lightgbm="LightGBM", xgboost="XGBoost", hybrid_ga_no_temporal="FlightFormer-GA, no temporal", xgboost_ga="XGBoost + GA",
             random_forest="Random Forest", logistic_regression="Logistic Regression")
FEATURES = dict(CHAIN_CARRIED_DELAY="Delay carried from earlier flights", CHAIN_LAST_DELAY="Aircraft's latest known delay", LEG1_KNOWN_DELAY="Previous flight's known delay",
                FLIGHT_RATE_28D="Flight number delay rate, 28 days", CARRIER_MEAN_3H="Airline's delay at origin, 3 h", LEG1_GROUND_TIME="Scheduled ground time", FLIGHT_RATE="Flight number delay rate",
                ORIGIN_ARR_MEAN_120="Arrival delay at origin, 2 h", CARRIER_ORIGIN_OVERDUE_SHARE="Airline's overdue share at origin", SYSTEM_OVERDUE_SHARE="Overdue share, all airports",
                T_LATE15="Transformer: 15+ min delay", T_MINUTES="Transformer: delay length", T_LATE30="Transformer: 30+ min delay", T_LATE60="Transformer: 60+ min delay", MONTH_COS="Month (cosine)",
                INBOUND_DEP_DELAY="Incoming flight's departure delay", ROUTE_RATE_30D="Route delay rate, 30 days", ORIGIN_OVERDUE_SHARE="Overdue share at origin", SCHEDULED_DEPARTURE="Scheduled departure time")


def style(ax, axis="x"):
    for side in ("top", "right", "left" if axis == "x" else "top"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(GRAY)
    ax.grid(axis=axis, color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT, labelsize=8)


def save(fig, name):
    for ending in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ending}", dpi=300, facecolor="white")
    plt.close(fig)


def architecture(final=False):
    """final: the model with weather and richer inputs; otherwise the earlier version."""
    fig, ax = plt.subplots(figsize=(WIDE, 4.3))
    ax.set(xlim=(0, 100), ylim=(0, 60))
    ax.axis("off")

    def box(x, y, w, h, title, text="", edge=GRAY, fill="#f6f7f9", size=8.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.1))
        ax.text(x + w / 2, y + h - (2.8 if text else h / 2), title, ha="center", va="center", fontsize=size, fontweight="bold", color=INK)
        if text:
            ax.text(x + w / 2, (y + y + h - 4) / 2, text, ha="center", va="center", fontsize=7.1, color=SOFT, linespacing=1.4)

    def arrow(*points):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot(*zip(a, b), color=SOFT, lw=1.1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=9, color=SOFT, lw=1.1, shrinkA=0, shrinkB=0))

    box(1, 21, 16, 18, "US flight records", "2015 to build and test\n(5.7 M flights)\n2016 held out\n(5.6 M flights)" if final else "2015 to build and test\n(5.7 M flights)\n2016 held out\n(1.3 M flights)")
    if final:
        box(1, 3, 16, 12, "Weather", "43 busiest airports\nReports and forecasts")
        ax.plot([17, 19, 19], [9, 9, 30], color=SOFT, lw=1.1)
        box(21, 15, 20, 30, "255 inputs", "Schedule and delay history\nLive airport delays and load\nAircraft's last 4 flights\nWhen the aircraft is ready\nWeather and forecasts\nAirport's last 4 hours\nLate aircraft swaps hidden")
    else:
        box(21, 17, 20, 26, "Leak-aware features", "Schedule and congestion\nDelay history\nLive airport delays\nAircraft's last 4 flights\nAirport's last 4 hours\nLate aircraft swaps hidden")
    box(47, 34, 24, 24, "Temporal FT-Transformer", "Category and numeric tokens\nAttention over the aircraft's flights\nand the airport's recent hours\nLearns four tasks: delays over\n15, 30, 60 min and delay length", BLUE, "#e9f2fd")
    box(47, 3, 24, 22, "Sequence XGBoost", f"Gradient-boosted trees\n{255 if final else 146} columns, with the same\nsequences as plain inputs", BLUE, "#e9f2fd")
    box(77, 21, 21, 18, "Log-odds fusion", "Average of both scores\n(50-50, checked on October)\nThen one alert threshold", ORANGE, "#fef0e8")
    box(77, 3, 21, 9, "Delay probability", "2 hours before departure")
    arrow((17, 30), (21, 30))
    ax.plot([41, 44], [30, 30], color=SOFT, lw=1.1)
    arrow((44, 30), (44, 46), (47, 46))
    arrow((44, 30), (44, 14), (47, 14))
    arrow((71, 46), (87.5, 46), (87.5, 39))
    arrow((71, 14), (74, 14), (74, 30), (77, 30))
    arrow((87.5, 21), (87.5, 12))
    ax.text(77, 55.5, "FlightFormer-Fusion", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(77, 51.8, "Final hybrid" if final else "Proposed hybrid", fontsize=8, color=SOFT, va="center")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig21_final_architecture" if final else "fig1_architecture")


def weights():
    rows = load("results/two_hour_clean/fusion/weights.json")
    share = [100 * r["transformer_share"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.6))
    for ax, key, title in zip(axes, ("ap", "f1", "roc_auc"), ("(a) Average precision", "(b) F1", "(c) ROC-AUC")):
        for part, color, marker, label in (("unseen_2016", BLUE, "o", "Jan-Mar 2016"), ("november_december", AQUA, "D", "Nov-Dec 2015"), ("october", ORANGE, "s", "October 2015 (validation)")):
            y = [100 * (r[part][key] - max(rows[0][part][key], rows[-1][part][key])) for r in rows]
            ax.plot(share, y, marker=marker, color=color, lw=1.8, ms=4, label=label)
        ax.axvline(50, color=GRAY, lw=1, ls=(0, (3, 3)))
        ax.axhline(0, color=SOFT, lw=.8)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Transformer's share (%)", fontsize=8, color=SOFT)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        style(ax, "y")
    axes[0].set_ylabel("Points above the\nbetter single model", fontsize=8, color=SOFT)
    fig.tight_layout(w_pad=1)
    fig.subplots_adjust(bottom=.31)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.8, frameon=False)
    save(fig, "fig8_fusion_weights")


def fusion_shap():
    data = load("results/two_hour_clean/fusion/group_shap.json")["groups"]
    label = dict(aircraft="Aircraft's earlier flights", airline_history="Airline and flight delay history", schedule="Schedule and calendar", network_now="Airline and network delays now", origin_now="Origin airport delays now",
                 destination_now="Destination airport delays now", destination_history="Destination and route history", origin_history="Origin airport history")
    order = sorted(data, key=lambda k: data[k]["fusion"])
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.barh(range(len(order)), [data[k]["fusion"] for k in order], height=.62, color=BLUE)
    for i, k in enumerate(order):
        ax.text(data[k]["fusion"] + .012, i, f"{data[k]['fusion']:.2f}", va="center", fontsize=7.5, color=SOFT)
    ax.set_yticks(range(len(order)), [label[k] for k in order], fontsize=7.6)
    ax.set_xlim(0, .84)
    ax.set_xlabel("Mean |Shapley value| (log-odds)", fontsize=8, color=SOFT)
    style(ax)
    fig.tight_layout()
    save(fig, "fig9_fusion_shap")


def results(old, new):
    base = load(STUDY / "baselines.json")
    for part, key in ((old, "november_december"), (new, "unseen_2016")):
        part["models"].update({k: base[k][key] for k in ("random_forest", "logistic_regression")})
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.5), width_ratios=(1, 1.02))
    order = sorted([k for k in NAMES if k not in ("combined", "xgboost_ga", "hybrid_ga_no_temporal")], key=lambda k: new["models"][k]["ap"])
    for i, k in enumerate(order):
        x, y = new["models"][k]["ap"] * 100, old["models"][k]["ap"] * 100
        a.plot([x, y], [i, i], color=GRID, lw=2, zorder=1)
        a.scatter(y, i, s=34, color=GRAY, zorder=2, label="Nov-Dec 2015" if i == 0 else None)
        a.scatter(x, i, s=38, color=BLUE, zorder=3, label="Jan-Mar 2016 (unseen)" if i == 0 else None)
        if k in ("fusion", "hybrid_ga", "xgboost"):
            a.text(x - .3, i, f"{x:.1f}", ha="right", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=8)
    a.set_xlim(55.6, 67.4)
    a.set_xlabel("Average precision (%)", fontsize=8, color=SOFT)
    a.set_title("Average precision", fontsize=9, loc="left", color=INK)
    style(a)
    a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.3, -.16), ncol=2, handletextpad=.2, columnspacing=1)
    keep = [("fusion", "xgboost"), ("fusion", "lightgbm"), ("fusion", "hybrid_ga"), ("fusion", "xgboost_sequence"), ("fusion", "transformer"), ("hybrid_ga", "xgboost")]
    rows = {r["comparison"]: r for r in new["significance"]["ap"] + load(STUDY / "extra_tests.json")["unseen_2016"]["ap"]}
    for i, (x, y) in enumerate(reversed(keep)):
        r = rows[f"{x} - {y}"]
        low, high = (v * 100 for v in r["ci95"])
        b.plot([low, high], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        b.scatter(r["difference"] * 100, i, s=34, color=BLUE, zorder=3)
        b.text(1.42, i, "<0.001" if r["p_holm"] < .001 else f"{r['p_holm']:.3f}", fontsize=7.5, color=SOFT, va="center")
    b.text(1.42, len(keep) - .35, "Adj. p", fontsize=7.5, color=INK, va="center")
    b.axvline(0, color=SOFT, lw=1)
    b.set_yticks(range(len(keep)), [f"{NAMES[x]}\nvs {NAMES[y]}" for x, y in reversed(keep)], fontsize=7.5)
    b.set_xlim(-.1, 1.85)
    b.set_xticks([0, .5, 1])
    b.set_xlabel("Points, 95% interval (2016)", fontsize=8, color=SOFT)
    b.set_title("Paired differences", fontsize=9, loc="left", color=INK)
    style(b)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig2_results")


def confusion(new, final=False):
    c = load(RICHER / "october_december_2016.json")["periods"]["2016_4"]["models"]["new_fusion"] if final else new["models"]["fusion"]["points"]["best_f1"]
    cells = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    share = cells / cells.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#e9f2fd", "#1757ac"]), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i, j]:,}\n{share[i, j]:.0%} of row", ha="center", va="center", fontsize=8.5, color="white" if share[i, j] > .55 else INK)
    ax.set_xticks([0, 1], ["Predicted on time", "Predicted delayed"], fontsize=8)
    ax.set_yticks([0, 1], ["On time", "Delayed"], fontsize=8)
    ax.set_title("Final test, October-December 2016" if final else "Fusion model, January-March 2016", fontsize=9, loc="left", color=INK)
    ax.tick_params(length=0, colors=SOFT)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    save(fig, "fig26_confusion_final" if final else "fig3_confusion_matrix")


def sensitivity():
    size, ga, tf = load(STUDY / "sizes.json"), load(FINAL / "ga_sensitivity.json"), load("results/two_hour_clean/flightformer2_search.json")["trials"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.1), width_ratios=(1, .9, 1.05))
    a = axes[0]
    for key, color, label, mark in (("fusion", ORANGE, "Fusion", "s"), ("transformer", AQUA, "FT-Transformer", "D"), ("xgboost_sequence", BLUE, "XGBoost + seq.", "o")):
        a.plot([r["rows"] / 1e6 for r in size], [100 * r["models"][key]["october"]["ap"] for r in size], marker=mark, color=color, lw=2, ms=4.5, label=label)
    a.set_xlabel("Training flights (millions)", fontsize=8, color=SOFT)
    a.set_ylabel("October AP (%)", fontsize=8, color=SOFT)
    a.set_title("(a) Training size", fontsize=9, loc="left", color=INK)
    a.legend(fontsize=7.2, frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0))
    a.set_ylim(52, 56.6)
    style(a, "y")
    b = axes[1]
    for i, r in enumerate(reversed(ga)):
        b.scatter(r["october_ap"] * 100, i, s=32, color=GRAY if r["change"] == "base" else ORANGE, zorder=3)
    b.axvline(ga[0]["october_ap"] * 100, color=GRAY, lw=1, ls=(0, (3, 3)))
    b.set_yticks(range(len(ga)), [r["change"].capitalize() for r in reversed(ga)], fontsize=7.5)
    b.set_xlim(54.5, 56.5)
    b.set_xlabel("October AP (%)", fontsize=8, color=SOFT)
    b.set_title("(b) GA settings", fontsize=9, loc="left", color=INK)
    style(b)
    c = axes[2]
    label = {0: "Start (no FT tokens)", 1: "FT tokens", 2: "Learning rate 0.001", 3: "Learning rate 0.004", 4: "Dropout 0", 5: "Dropout 0.2", 6: "2 layers", 7: "4 layers", 8: "8 heads", 9: "Dimension 64", 10: "Temporal attention*"}
    for i, r in enumerate(reversed(tf)):
        c.scatter(r["july_ap"] * 100, i, s=32, color=BLUE, zorder=3)
    c.set_yticks(range(len(tf)), [label[i] for i in reversed(range(len(tf)))], fontsize=7.5)
    c.set_xlim(67.2, 71)
    c.set_xlabel("July AP (%), before leak fix", fontsize=8, color=SOFT)
    c.set_title("(c) Transformer settings", fontsize=9, loc="left", color=INK)
    style(c)
    fig.tight_layout(w_pad=.8)
    fig.subplots_adjust(bottom=.21)
    fig.text(.995, .015, "* overstated: this input carried most of the leak", ha="right", fontsize=6.8, color=SOFT)
    save(fig, "fig4_sensitivity")


def shap():
    data = load(FINAL / "shap.json")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 3.1))
    for ax, key, title in zip(axes, ("xgboost_sequence", "hybrid_ga"), ("(a) XGBoost + sequences", "(b) FlightFormer-GA")):
        rows = data[key][:10][::-1]
        ax.barh(range(10), [r["mean_abs"] for r in rows], height=.62, color=BLUE)
        for i, r in enumerate(rows):
            ax.text(r["mean_abs"] + .008, i, f"{r['mean_abs']:.2f}", va="center", fontsize=7.2, color=SOFT)
        ax.set_yticks(range(10), [FEATURES.get(r["feature"], r["feature"]) for r in rows], fontsize=7.4)
        ax.set_xlim(0, .56)
        ax.set_xlabel("Mean |SHAP value| (log-odds)", fontsize=8, color=SOFT)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        style(ax)
    fig.tight_layout(w_pad=1)
    save(fig, "fig5_shap")


def ablation(old, new):
    rows = [("Temporal attention removed", "hybrid_ga_no_temporal", "hybrid_ga"), ("Transformer removed", "xgboost_ga", "hybrid_ga"), ("GA removed", "hybrid", "hybrid_ga"),
            ("Transformer removed\nfrom Fusion", "xgboost_sequence", "fusion"), ("XGBoost removed\nfrom Fusion", "transformer", "fusion")]
    fig, ax = plt.subplots(figsize=(3.5, 3))
    for part, color, shift, label in ((old, GRAY, .19, "Nov-Dec 2015"), (new, BLUE, -.19, "Jan-Mar 2016 (unseen)")):
        for i, (_, without, full) in enumerate(reversed(rows)):
            d = 100 * (part["models"][without]["ap"] - part["models"][full]["ap"])
            ax.barh(i + shift, d, height=.34, color=color, label=label if i == 0 else None)
            ax.text(d + (.02 if d > 0 else -.02), i + shift, f"{d:+.2f}", ha="left" if d > 0 else "right", va="center", fontsize=7, color=SOFT)
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=7.5)
    ax.set_xlim(-1.02, .62)
    ax.set_xlabel("Change in AP (points)", fontsize=8, color=SOFT)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.2, -.18), ncol=2, handlelength=1, columnspacing=1)
    fig.tight_layout()
    save(fig, "fig6_ablation")


def scalability():
    rows = [json.loads(line) for f in ("results/two_hour/final/scaling.jsonl", STUDY / "scaling.jsonl") for line in Path(f).read_text().splitlines()]
    of = lambda k: sorted((r for r in rows if r["model"] == k), key=lambda r: r["rows"])
    both = [dict(rows=t["rows"], train_seconds=x["train_seconds"] + t["train_seconds"], inference_seconds_200k=x["inference_seconds_200k"] + t["inference_seconds_200k"], peak_mb=max(x["peak_mb"], t["peak_mb"]))
            for x, t in zip(of("xgboost_sequence"), of("transformer"))]
    series = [("XGBoost", of("xgboost"), BLUE, "o"), ("FlightFormer-Fusion", both, ORANGE, "s"), ("FlightFormer-GA*", of("hybrid_ga"), AQUA, "D"), ("LightGBM", of("lightgbm"), YELLOW, "^")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.9))
    for ax, key, title, unit in zip(axes, ("train_seconds", "inference_seconds_200k", "peak_mb"), ("(a) Training time", "(b) Scoring 200,000 flights", "(c) Peak memory"), ("Seconds (log scale)", "Seconds (log scale)", "MiB")):
        for name, r, color, marker in series:
            ax.plot([v["rows"] / 1e6 for v in r], [v[key] for v in r], marker=marker, color=color, lw=1.8, ms=4.5, label=name)
        if key != "peak_mb":
            ax.set_yscale("log")
        ax.set_xlabel("Training flights (millions)", fontsize=8, color=SOFT)
        ax.set_ylabel(unit, fontsize=8, color=SOFT)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        style(ax, "y")
        ax.minorticks_off()
    axes[2].set_ylim(0)
    fig.tight_layout(w_pad=1)
    fig.subplots_adjust(bottom=.31)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.8, frameon=False, bbox_to_anchor=(.5, .04))
    fig.text(.995, .015, "* excludes its Transformer and the genetic search", ha="right", fontsize=6.8, color=SOFT)
    save(fig, "fig7_scalability")


def curves():
    pr, cal = load(STUDY / "pr_curve.json"), load(STUDY / "reliability.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.2), layout="constrained")
    for k, color in (("xgboost", GRAY), ("transformer", ORANGE), ("fusion", BLUE)):
        a.plot(pr["recall"], pr["precision"][k], color=color, lw=2, label=NAMES[k])
    a.axhline(pr["prevalence"], color=SOFT, lw=1, ls=(0, (4, 3)))
    a.text(.01, pr["prevalence"] + .02, "Guessing", fontsize=7.5, color=SOFT)
    a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall (share of delays caught)", ylabel="Precision (share of alerts that are right)")
    a.legend(frameon=False, fontsize=7.5, loc="upper right")
    a.set_title("Precision and recall", fontsize=9, loc="left", fontweight="bold", color=INK)
    b.plot([0, 1], [0, 1], color=SOFT, lw=1, ls=(0, (4, 3)))
    b.text(.6, .5, "Perfect", fontsize=7.5, color=SOFT)
    b.plot(*zip(*cal["equal"]), color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=.8)
    b.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted delay probability", ylabel="Share actually delayed")
    b.set_title("Can the probabilities be trusted?", fontsize=9, loc="left", fontweight="bold", color=INK)
    for ax in (a, b):
        style(ax, "both")
        ax.xaxis.label.set(size=8, color=SOFT), ax.yaxis.label.set(size=8, color=SOFT)
    save(fig, "fig10_curves")


def subgroups():
    rows = [r for r in load(STUDY / "subgroups.json")]
    airlines = dict(AA="American", AS="Alaska", B6="JetBlue", DL="Delta", EV="ExpressJet", F9="Frontier", HA="Hawaiian", NK="Spirit", OO="SkyWest", UA="United", VX="Virgin America", WN="Southwest")
    left = [("Airline", "airline"), ("Airport", "airport")]
    right = [("Month", "month"), ("Departure time", "departure"), ("Aircraft information", "aircraft information")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 4.6), layout="constrained")
    for ax, blocks in zip(axes, (left, right)):
        place, ticks, labels = 0, [], []
        for title, kind in blocks:
            ax.text(-.02, place, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold", color=INK)
            place += 1
            for r in [r for r in rows if r["kind"] == kind]:
                ax.plot([100 * r["xgboost"], 100 * r["fusion"]], [place] * 2, color=GRID, lw=2.5, zorder=1)
                ax.scatter(100 * r["xgboost"], place, s=26, color=GRAY, zorder=2, ec="white", lw=.6)
                ax.scatter(100 * r["fusion"], place, s=26, color=BLUE, zorder=3, ec="white", lw=.6)
                ticks.append(place), labels.append(airlines.get(r["group"], r["group"]) if kind == "airline" else r["group"])
                place += 1
            place += .6
        ax.set_yticks(ticks, labels)
        ax.set(ylim=(place, -.8), xlim=(20, 85), xlabel="Average precision (%)")
        style(ax)
        ax.xaxis.label.set(size=8, color=SOFT)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=l) for c, l in ((GRAY, "XGBoost"), (BLUE, "FlightFormer-Fusion"))]
    fig.legend(handles=handles, loc="outside upper left", ncols=2, frameon=False, fontsize=8)
    save(fig, "fig11_groups")


def swarm(final=False):
    """final: the final XGBoost, with the effect of each group of inputs beside it; otherwise the earlier version."""
    from matplotlib.colors import LinearSegmentedColormap
    rows, rng = load(RICHER / "swarm.json" if final else STUDY / "swarm.json"), np.random.default_rng(0)
    more = dict(SCHEDULED_DEPARTURE="Scheduled departure time", ROUTE_RATE_7D="Route delay rate, 7 days", ORIGIN_TAXI_OUT_90="Taxi-out time at origin, 90 min",
                AIRCRAFT_READY_LATE="How late the aircraft will be ready", AIRCRAFT_READY_LATE_MEDIAN="Same, with usual turnaround", LOAD_CARRIER_NEXT_120="Airline's flights due, next 2 h",
                LIVE_CARRIER_ORIGIN_MEAN_180="Airline's delay at origin, 3 h", HIST_ROUTE_PART_MINUTES_28="Route's mean delay, 28 days", AIRLINE_ALL_DEP_LATE_60="Airline's late share, 1 h")
    ramp = LinearSegmentedColormap.from_list("value", [BLUE, "#d9d9d9", ORANGE])
    if final:
        fig, (ax, groups) = plt.subplots(1, 2, figsize=(WIDE, 3.7), layout="constrained", width_ratios=[1.6, 1])
        found = sorted(load(RICHER / "importance.json")["groups"].items(), key=lambda g: g[1])
        groups.barh([k.replace("New: ", "").capitalize().replace("Other current inputs", "All other inputs") for k, _ in found], [v for _, v in found], height=.62, color=[BLUE if k.startswith("New") else GRAY for k, _ in found])
        for i, (_, v) in enumerate(found):
            groups.annotate(f"{v:.2f}", (v, i), (3, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
        groups.set_xlim(0, .92)
        groups.set_xlabel("Mean effect (log-odds)", fontsize=8, color=SOFT)
        groups.set_title("(b) By group", fontsize=9, loc="left", color=INK)
        groups.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in ((BLUE, "Added last"), (GRAY, "Earlier inputs"))], loc="lower right", frameon=False, fontsize=7, handlelength=.9, handletextpad=.5, bbox_to_anchor=(1.06, .16))
        style(groups)
        ax.set_title("(a) Ten strongest inputs", fontsize=9, loc="left", color=INK)
    else:
        fig, ax = plt.subplots(figsize=(WIDE, 4.2), layout="constrained")
    for i, r in enumerate(rows):
        s, v = np.array(r["shap"]), np.array([np.nan if x is None else x for x in r["value"]])
        rank = np.full(len(v), np.nan)
        ok = ~np.isnan(v)
        rank[ok] = np.searchsorted(np.sort(v[ok]), v[ok], side="right") / ok.sum()
        # Spread points by local density so that the width shows how many flights share a value.
        bins = np.digitize(s, np.linspace(s.min(), s.max(), 60))
        crowd = np.bincount(bins, minlength=62)[bins]
        y = i + rng.uniform(-1, 1, len(s)) * .38 * np.sqrt(crowd / crowd.max())
        ax.scatter(s[~ok], y[~ok], s=4, color="#ececec", lw=0)
        ax.scatter(s[ok], y[ok], s=4, c=rank[ok], cmap=ramp, vmin=0, vmax=1, lw=0)
    ax.axvline(0, color=SOFT, lw=.8)
    ax.set_yticks(range(len(rows)), [FEATURES.get(r["name"], more.get(r["name"], r["name"])) for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Effect on the score (log-odds); right = more delay risk" if final else "Effect on the score (log-odds): left lowers the delay risk, right raises it", fontsize=8, color=SOFT)
    style(ax)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=ramp), ax=ax, ticks=[0, 1], aspect=30, pad=.02)
    bar.ax.set_yticklabels(["Low", "High"], fontsize=8, color=SOFT)
    bar.set_label("Input value" if final else "Input value (pale: missing)", fontsize=8, color=SOFT)
    bar.outline.set_visible(False)
    save(fig, "fig24_shap_final" if final else "fig12_shap_direction")


def two_tests():
    later, first = load(STUDY / "april_june_2016.json")["models"], load(FINAL / "unseen.json")["unseen_2016"]["models"]
    simple = load(STUDY / "baselines.json")
    old = lambda k: simple[k]["unseen_2016"]["ap"] if k in simple else first[k]["ap"]
    order = [k for k in ("fusion", "transformer", "hybrid_ga", "xgboost_sequence", "lightgbm", "xgboost", "random_forest", "logistic_regression") if k in later]
    order.sort(key=lambda k: -later[k]["ap"])
    fig, ax = plt.subplots(figsize=(WIDE, 3.1), layout="constrained")
    for i, k in enumerate(order):
        a, b = 100 * old(k), 100 * later[k]["ap"]
        ax.plot([a, b], [i, i], color=GRID, lw=2.5, zorder=1)
        ax.scatter(a, i, s=44, color=GRAY, zorder=2, ec="white", lw=.8), ax.scatter(b, i, s=44, color=BLUE, zorder=3, ec="white", lw=.8)
        ax.annotate(f"{a:.1f}", (a, i), (-7, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=SOFT)
        ax.annotate(f"{b:.1f}", (b, i), (7, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold" if k == "fusion" else "normal")
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order])
    ax.set(ylim=(len(order) - .5, -.6), xlabel="Average precision (%)")
    ax.margins(x=.08)
    style(ax)
    ax.xaxis.label.set(size=8, color=SOFT)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, ms=7, label=l) for c, l in ((GRAY, "January-March 2016"), (BLUE, "April-June 2016"))], loc="outside upper left", ncols=2, frameon=False, fontsize=8)
    save(fig, "fig14_two_unseen_tests")


def settings():
    """October or July AP for one changed setting at a time."""
    trials, legs = load(STUDY / "retune.json"), load(STUDY / "lengths.json")
    base = [100 * t["july_ap"] for t in trials if t["label"] == "Current settings"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.3), layout="constrained", width_ratios=[1.25, 1])
    others = [t for t in trials if t["label"] != "Current settings"]
    a.axvspan(min(base), max(base), color="#e9f2fd", lw=0)
    a.axvline(np.mean(base), color=BLUE, lw=1.4)
    for i, t in enumerate(others):
        a.scatter(100 * t["july_ap"], i, s=30, color=INK, zorder=3)
    a.set_yticks(range(len(others)), [t["label"] for t in others])
    a.set(ylim=(len(others) - .4, -.6), xlabel="Average precision in July (%)")
    a.set_title("Transformer settings (blue: current, 3 seeds)", fontsize=9, loc="left", fontweight="bold", color=INK)
    style(a)
    k = sorted((r for r in legs if r["hours"] == 4), key=lambda r: r["legs"])
    b.plot(range(len(k)), [100 * r["october_ap"] for r in k], color=BLUE, lw=2, marker="o", ms=6, mec="white")
    for i, r in enumerate(k):
        b.annotate(f"{100 * r['october_ap']:.2f}", (i, 100 * r["october_ap"]), (0, 7) if i else (8, -3), textcoords="offset points", ha="center" if i else "left", fontsize=7.5, color=SOFT)
    b.set_xticks(range(len(k)), [r["legs"] for r in k])
    b.margins(x=.1, y=.25)
    b.set(xlabel="Earlier flights of the aircraft given to XGBoost", ylabel="Average precision in October (%)")
    b.set_title("Sequence length", fontsize=9, loc="left", fontweight="bold", color=INK)
    style(b, "y")
    for ax in (a, b):
        ax.xaxis.label.set(size=8, color=SOFT), ax.yaxis.label.set(size=8, color=SOFT)
    save(fig, "fig13_settings")


def canvas(height, top):
    fig, ax = plt.subplots(figsize=(WIDE, height))
    ax.set(xlim=(0, 100), ylim=(0, top))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def box(x, y, w, h, title, text="", edge=GRAY, fill="#f6f7f9"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec=edge, lw=1.1))
        ax.text(x + w / 2, y + h - (2.7 if text else h / 2), title, ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)
        if text:
            ax.text(x + w / 2, y + (h - 4) / 2, text, ha="center", va="center", fontsize=7, color=SOFT, linespacing=1.35)

    def arrow(*points, color=SOFT, label=None, at=None, ha="center"):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot(*zip(a, b), color=color, lw=1.1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1, shrinkA=0, shrinkB=0))
        if label:
            ax.text(*at, label, fontsize=7, color=INK, ha=ha, va="center")
    return fig, ax, box, arrow


def pipeline(final=False):
    fig, ax, box, arrow = canvas(3.5, 49)
    ax.plot([4, 96], [38, 38], color=SOFT, lw=1.4)
    for x, name in ((8, "Days before"), (32, "Aircraft's earlier flights"), (62, "Prediction cutoff"), (90, "Scheduled departure")):
        ax.scatter(x, 38, s=34, color=ORANGE if x == 62 else SOFT, zorder=3)
        ax.text(x, 41.3, name, ha="center", fontsize=7.8, fontweight="bold" if x == 62 else "normal", color=INK)
    ax.plot([62, 62], [1, 38], color=ORANGE, lw=1.3, ls=(0, (4, 3)))
    ax.annotate("", (89, 46), (63, 46), arrowprops=dict(arrowstyle="<->", color=SOFT, lw=1))
    ax.text(76, 47.6, "2 hours", ha="center", fontsize=7.8, color=INK)
    if final:
        box(1, 19, 14, 14, "Delay history", "Airline, route,\nairport, hour.\nAt least 2 days old")
        box(16.2, 19, 14, 14, "Aircraft", "Last 4 flights and\nwhen it is ready.\nLate swaps hidden")
        box(31.4, 19, 14, 14, "Airport", "Delays, backlog and\nflights due, against\nnormal capacity")
        box(46.6, 19, 13.4, 14, "Weather", "Latest report, and\nforecast for the\ndeparture time")
    else:
        box(1, 19, 17, 14, "Delay history", "Airline, route, airport,\nflight number.\nAt least 2 days old")
        box(20.5, 19, 19, 14, "Aircraft's flights", "Last 4 flights, with delays\nknown by the cutoff.\nLate swaps hidden")
        box(42, 19, 17.5, 14, "Airport's last hours", "Delays, overdue flights,\ntaxi times, using events\nup to the cutoff")
    box(1, 2, 24, 12, "Timetable", "Published times, distance,\nplanned traffic")
    box(33, 2, 26.5, 12, "Models", f"{255 if final else 146} columns for XGBoost.\nTokens and sequences for\nthe Transformer", BLUE, "#e9f2fd")
    for x in ((8, 23.2, 38.4) if final else (9.5, 30)):
        arrow((x, 19), (x, 16.5), (46, 16.5), (46, 14))
    arrow((53.3 if final else 50.7, 19), (53.3 if final else 50.7, 14)), arrow((25, 8), (33, 8))
    box(66, 19, 31, 14, "Not used as input", "Anything after the cutoff: this flight's delay,\nlater landings, delay causes,\n" + ("later weather reports" if final else "observed weather"), GRAY, "#ffffff")
    box(66, 2, 31, 12, "Output", "Probability of leaving 15 or more\nminutes late, then one alert threshold", ORANGE, "#fef0e8")
    arrow((59.5, 8), (66, 8))
    save(fig, "fig22_final_pipeline" if final else "fig15_pipeline")


def two_fusions():
    fig, ax, box, arrow = canvas(4.1, 57)
    ax.text(1, 54.5, "(a) Full Fusion: every flight uses both models", fontsize=9, fontweight="bold", color=INK, va="center")
    box(1, 37, 15, 10, "All flights")
    box(28, 43.5, 22, 8, "XGBoost + sequences", "", BLUE, "#e9f2fd"), box(28, 32.5, 22, 8, "FT-Transformer", "", BLUE, "#e9f2fd")
    box(60, 37, 17, 10, "Average", "50-50, log-odds", ORANGE, "#fef0e8"), box(84, 37, 15, 10, "Delay score")
    arrow((16, 42), (22, 42), (22, 47.5), (28, 47.5)), arrow((16, 42), (22, 42), (22, 36.5), (28, 36.5))
    arrow((50, 47.5), (55, 47.5), (55, 43.5), (60, 43.5)), arrow((50, 36.5), (55, 36.5), (55, 40.5), (60, 40.5)), arrow((77, 42), (84, 42))
    ax.plot([0, 100], [28.8, 28.8], color=GRID, lw=1)
    ax.text(1, 26, "(b) Selective Fusion: the Transformer sees only the flights it is likely to help", fontsize=9, fontweight="bold", color=INK, va="center")
    box(1, 11, 11, 10, "All flights"), box(16, 11, 18, 10, "XGBoost\n+ sequences", "", BLUE, "#e9f2fd")
    box(39, 9.5, 18, 13, "Routing rule", "Uses only the\nXGBoost score", ORANGE, "#fef0e8")
    box(63, 2, 16, 9, "FT-Transformer", "", BLUE, "#e9f2fd"), box(84, 2, 15, 9, "Average", "50-50", ORANGE, "#fef0e8"), box(84, 16, 15, 8, "Delay score")
    arrow((12, 16), (16, 16)), arrow((34, 16), (39, 16))
    arrow((57, 20), (84, 20), label="Other flights keep the XGBoost score", at=(70.5, 22))
    arrow((57, 12.5), (60, 12.5), (60, 6.5), (63, 6.5), label="Selected flights", at=(61, 13), ha="left"), arrow((79, 6.5), (84, 6.5)), arrow((91.5, 11), (91.5, 16))
    save(fig, "fig16_full_and_selective_fusion")


EVIDENCE = Path("results/two_hour_clean/evidence")


def efficiency():
    """AP and F1 against measured time for both routing rules and random picks."""
    d, t = load(EVIDENCE / "routing.json"), load(EVIDENCE / "timing.json")["sizes"]["100000"]
    part, fig = "april_june_2016", None
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 3.3), layout="constrained", width_ratios=[1.35, 1])
    for ax, m, title in zip(axes, ("ap", "f1"), ("Average precision (%)", "F1 (%)")):
        for rule, color, marker, label in (("bands", BLUE, "o", "Score-band rule (new)"), ("distance", ORANGE, "s", "Distance rule (old)")):
            r = d["rules"][rule]
            time = [t["distance_" + b if b in ("0", "100") else f"{rule}_{b}"]["median"] for b in r]
            ax.plot(time, [100 * v[part][m] for v in r.values()], color=color, marker=marker, lw=1.8, ms=5, mec="white", mew=.7, label=label)
            if m == "ap":
                for b, x, v in zip(r, time, r.values()):
                    if (rule == "bands") and b != "100" or b == "100" and rule == "distance":
                        ax.annotate(b + "%", (x, 100 * v[part][m]), (0, 6) if b != "0" else (10, -3), textcoords="offset points", ha="center", fontsize=7.2, color=SOFT)
        ax.plot([t[f"distance_{b}"]["median"] for b in d["random"]], [100 * v[part][m + "_mean"] for v in d["random"].values()], color=GRAY, marker="^", lw=1.4, ms=5, mec="white", mew=.7, label="Random flights (10 seeds)")
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold", color=INK)
        ax.set_xlabel("Seconds per 100,000 flights", fontsize=8, color=SOFT)
        ax.margins(y=.13)
        style(ax, "both")
    low, high = axes[0].get_ylim()
    middle = 100 * d["rules"]["distance"]["100"][part]["f1"]
    axes[1].set_ylim(middle - (high - low) / 2, middle + (high - low) / 2)  # same scale in both panels
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "fig17_efficiency")


def disagreement():
    """What Fusion changes compared with XGBoost + sequences, per 10,000 flights."""
    d = load(EVIDENCE / "disagreement.json")["periods"]
    last = EVIDENCE / "july_september_2016.json"
    periods = [("Oct 2015", d["october"]), ("Nov-Dec 2015", d["november_december"]), ("Jan-Mar 2016", d["unseen_2016"]), ("Apr-Jun 2016", d["april_june_2016"])]
    if last.exists():
        periods.append(("Jul-Sep 2016", load(last)["disagreement"]))
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, .5 * len(periods) + 1.1), layout="constrained", sharey=True)
    for ax, good, bad, title, names in ((axes[0], "delays_rescued", "delays_newly_missed", "Delayed flights", ("Newly caught", "Newly missed")), (axes[1], "false_alarms_removed", "false_alarms_added", "On-time flights", ("False alarms removed", "False alarms added"))):
        a, b = ([p["fusion_vs_xgboost"][k + "_per_10000"] for _, p in periods] for k in (good, bad))
        ax.barh(range(len(periods)), a, color=BLUE, height=.55), ax.barh(range(len(periods)), [-v for v in b], color=ORANGE, height=.55)
        for i, (u, v) in enumerate(zip(a, b)):
            ax.annotate(f"{u:.0f}", (u, i), (4, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK), ax.annotate(f"{v:.0f}", (-v, i), (-4, 0), textcoords="offset points", va="center", ha="right", fontsize=7.5, color=INK)
        ax.axvline(0, color=SOFT, lw=.8)
        wide = 1.25 * max(a + b)
        ax.set(xlim=(-wide, wide), xlabel="Flights per 10,000")
        ax.set_xticks([])
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold", color=INK, pad=16)
        ax.text(.52, 1.02, names[0], transform=ax.transAxes, fontsize=7.8, color=INK), ax.text(.48, 1.02, names[1], transform=ax.transAxes, fontsize=7.8, color=INK, ha="right")
        style(ax)
        ax.spines["bottom"].set_visible(False)
        ax.xaxis.label.set(size=8, color=SOFT)
    axes[0].set_yticks(range(len(periods)), [n for n, _ in periods])
    axes[0].invert_yaxis()
    save(fig, "fig18_disagreement")


def three_tests():
    """AP of the main models on the three unseen 2016 periods."""
    parts = [load(FINAL / "unseen.json")["unseen_2016"]["models"], load(STUDY / "april_june_2016.json")["models"], load(EVIDENCE / "july_september_2016.json")["models"]]
    order = ["fusion", "transformer", "hybrid_ga", "xgboost_sequence", "lightgbm", "xgboost"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.5), layout="constrained", sharey=True)
    for ax, models, title in zip(axes, parts, ("January-March", "April-June", "July-September")):
        v = [100 * models[k]["ap"] for k in order]
        low = min(v) - .45
        for i, (k, a) in enumerate(zip(order, v)):
            ax.plot([low, a], [i, i], color=GRID, lw=1.5, zorder=1)
            ax.scatter(a, i, s=42, color=BLUE if k == "fusion" else GRAY, zorder=3)
            ax.annotate(f"{a:.1f}", (a, i), (7, 0), textcoords="offset points", va="center", fontsize=7.8, color=INK, fontweight="bold" if k == "fusion" else "normal")
        ax.set(xlim=(low, low + 2.1), ylim=(len(order) - .5, -.6), xlabel="Average precision (%)")
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold", color=INK)
        style(ax)
        ax.xaxis.label.set(size=8, color=SOFT)
    axes[0].set_yticks(range(len(order)), [NAMES[k] for k in order])
    save(fig, "fig19_three_unseen_tests")


def richer():
    """Current and new Fusion on the four quarters of 2016, and what each group of inputs added."""
    folder = Path("results/two_hour_linked/richer")
    early, last, screen, weather = (load(folder / f"{f}.json") for f in ("january_september_2016", "october_december_2016", "screen", "weather"))
    quarters = [*early["periods"].values(), *last["periods"].values()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3), layout="constrained", width_ratios=[1.25, 1])
    for i, q in enumerate(quarters):
        for k, color in (("plain_xgboost", GRAY), ("current_fusion", ORANGE), ("new_fusion", BLUE)):
            v = 100 * q["models"][k]["ap"]
            a.plot([i - .3, i + .3], [v, v], color=color, lw=3, solid_capstyle="round")
            a.annotate(f"{v:.1f}", (i, v), (0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=INK, fontweight="bold" if k == "new_fusion" else "normal")
    a.set_xticks(range(4), ["Jan-Mar", "Apr-Jun", "Jul-Sep", "Oct-Dec\n(final test)"])
    a.margins(y=.12)
    a.set_title("Average precision in 2016 (%)", fontsize=9, loc="left", fontweight="bold", color=INK, pad=20)
    a.legend(handles=[plt.Line2D([], [], color=c, lw=3, label=l) for c, l in ((GRAY, "XGBoost"), (ORANGE, "Earlier version"), (BLUE, "FlightFormer-Fusion"))], loc="lower left", bbox_to_anchor=(-.02, .985), ncols=3, frameon=False, fontsize=7.8, handlelength=1.2)
    style(a, "y")
    steps = [("Aircraft timing", screen[1]), ("Airport load", screen[2]), ("Delay history", screen[3]), ("These three together", screen[4]), ("+ weather and\nforecasts", weather[2])]
    for i, (label, r) in enumerate(steps):
        gain = [100 * (r[m]["ap"] - screen[0][m]["ap"]) for m in ("august", "october")]
        b.plot(gain, [i, i], color=GRID, lw=2, zorder=1)
        b.scatter(gain, [i, i], s=34, color=[SOFT, BLUE], zorder=3)
    b.axvline(0, color=SOFT, lw=.8)
    b.set_yticks(range(len(steps)), [n for n, _ in steps])
    b.invert_yaxis()
    b.set_xlabel("AP points gained by XGBoost, 2015", fontsize=8, color=SOFT)
    b.set_title("What each input group added", fontsize=9, loc="left", fontweight="bold", color=INK, pad=20)
    b.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=l) for c, l in ((SOFT, "August"), (BLUE, "October"))], loc="lower left", bbox_to_anchor=(-.02, .985), ncols=2, frameon=False, fontsize=7.8)
    style(b)
    save(fig, "fig20_richer_inputs")


def ablation_and_speed():
    """What the hybrid loses without each group of inputs, and the cost of full and Selective Fusion."""
    folder = Path("results/two_hour_linked/richer")
    r, speed, policy = load(folder / "ablation.json"), load(folder / "benchmark.json")["predict"]["1000000"], load(folder / "policy.json")["selective"]["bands"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.8), layout="constrained", width_ratios=[1.2, 1])
    tests = sorted(r["tests"]["last"]["ap"], key=lambda t: t["difference"])
    names = {"current inputs only": "All new inputs", "without weather and forecasts": "Weather and forecasts", "without delay history": "Delay history", "without airport load": "Airport load", "without aircraft timing": "Aircraft timing"}
    for i, t in enumerate(tests):
        low, mid, high = (100 * v for v in (t["ci95"][0], t["difference"], t["ci95"][1]))
        a.plot([low, high], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        a.scatter(mid, i, s=38, color=BLUE, zorder=3)
        a.annotate(f"{mid:+.2f}", (mid, i), (0, 6), textcoords="offset points", ha="center", fontsize=7.8, color=INK)
    a.set_yticks(range(len(tests)), [names[t["comparison"].split(" - ")[1]] for t in tests])
    a.set_ylim(-.5, len(tests) - .4)
    a.axvline(0, color=SOFT, lw=.8)
    a.set_xlabel("AP points the hybrid loses without them", fontsize=8, color=SOFT)
    a.set_title("What each new input group adds", fontsize=9, loc="left", fontweight="bold", color=INK)
    style(a)
    for k, label, color in (("0", "XGBoost only", GRAY), ("50", "Selective, 50%", ORANGE), ("100", "Full Fusion", BLUE)):
        x, y = speed[k]["median"], 100 * policy[k]["2016_4"]["ap"]
        b.scatter(x, y, s=60, color=color, zorder=3)
        b.annotate(f"{label}\n{x:.0f} s, {y:.2f}%", (x, y), (8, 0) if k == "0" else (0, -10), textcoords="offset points", ha="left" if k == "0" else "center", va="center" if k == "0" else "top", fontsize=7.5, color=INK, linespacing=1.3)
    b.set(xlim=(0, 95), ylim=(64.7, 65.5))
    b.set_xlabel("Seconds for a million flights, 2 CPU cores", fontsize=8, color=SOFT)
    b.set_title("Average precision and speed (%)", fontsize=9, loc="left", fontweight="bold", color=INK)
    style(b, "y")
    save(fig, "fig23_ablation_and_speed")


def final_sensitivity():
    """How the final model reacts to the fusion weight, the amount of training data and late reports."""
    policy, size, late, last = (load(RICHER / f"{f}.json") for f in ("policy", "benchmark", "late_reports", "october_december_2016"))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDE, 2.7), layout="constrained")
    shares = sorted(policy["weights"], key=float)
    a.plot([100 * float(w) for w in shares], [100 * policy["weights"][w]["2016_4"] for w in shares], marker="o", color=BLUE, lw=2, ms=5)
    a.scatter(50, 100 * policy["weights"]["0.5"]["2016_4"], s=70, facecolor="white", edgecolor=BLUE, lw=2, zorder=3)
    a.annotate("used: 50%", (50, 100 * policy["weights"]["0.5"]["2016_4"]), (0, -16), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    a.set(ylim=(64.6, 65.8), xticks=[30, 40, 50, 60, 70])
    a.set_xlabel("Transformer's share (%)", fontsize=8, color=SOFT)
    a.set_ylabel("Average precision (%)", fontsize=8, color=SOFT)
    a.set_title("(a) Fusion weight", fontsize=9, loc="left", color=INK)
    rows = sorted((v for k, v in size.items() if k.startswith("size_")), key=lambda v: v["flights"])
    dev = last["october_2015"]
    for key, color, mark, label in (("fusion", BLUE, "o", "Fusion"), ("transformer", AQUA, "D", "Transformer"), ("xgboost", ORANGE, "s", "XGBoost")):
        b.plot([v["flights"] / 1e6 for v in rows] + [4.085421], [100 * v[f"{key}_ap"] for v in rows] + [100 * dev[f"new_{key}"]], marker=mark, color=color, lw=2, ms=4.5, label=label)
    b.legend(fontsize=7.5, frameon=False, loc="lower right")
    b.set_xlabel("Training flights (millions)", fontsize=8, color=SOFT)
    b.set_title("(b) Training size, October 2015", fontsize=9, loc="left", color=INK)
    now = last["periods"]["2016_4"]["models"]
    for key, color, mark, label, dx in (("new_fusion", BLUE, "o", "Fusion", 0), ("new_xgboost", ORANGE, "s", "XGBoost", 0)):
        c.plot([0, 15, 30], [100 * now[key]["ap"]] + [100 * late[m][key]["ap"] for m in ("15", "30")], marker=mark, color=color, lw=2, ms=5, label=label)
    c.set_xticks([0, 15, 30])
    c.set_xlabel("Live reports arrive late by (minutes)", fontsize=8, color=SOFT)
    c.set_title("(c) Late reports", fontsize=9, loc="left", color=INK)
    c.legend(fontsize=7.5, frameon=False, loc="lower left")
    for ax in (a, b, c):
        style(ax, "y")
    save(fig, "fig25_sensitivity_final")


def final_scalability():
    """Training time and scoring speed of the final model on two CPU cores."""
    r = load(RICHER / "benchmark.json")
    rows = sorted((v for k, v in r.items() if k.startswith("size_")), key=lambda v: v["flights"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.7), layout="constrained")
    for key, color, mark, label in (("transformer", AQUA, "D", "Transformer"), ("xgboost", ORANGE, "s", "XGBoost")):
        x, y = [v["flights"] / 1e6 for v in rows], [v[f"{key}_seconds"] / 60 for v in rows]
        a.plot(x, y, marker=mark, color=color, lw=2, ms=5, label=label)
        a.annotate(f"{y[-1]:.0f} min", (x[-1], y[-1]), (6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    a.set(xlim=(0, 2.35), ylim=(0, 14.5))
    a.set_xlabel("Training flights (millions)", fontsize=8, color=SOFT)
    a.set_title("(a) Training time (minutes)", fontsize=9, loc="left", color=INK)
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    sizes = ("10000", "100000", "1000000")
    for key, color, mark, label in (("100", BLUE, "o", "Full Fusion"), ("50", MAGENTA, "D", "Selective Fusion"), ("0", ORANGE, "s", "XGBoost only")):
        y = [r["predict"][n][key]["median"] for n in sizes]
        b.plot([int(n) for n in sizes], y, marker=mark, color=color, lw=2, ms=5, label=label)
        b.annotate(f"{y[-1]:.0f} s", (1e6, y[-1]), (6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    b.set(xscale="log", yscale="log", xlim=(8e3, 1.8e6))
    b.set_xticks([1e4, 1e5, 1e6], ["10,000", "100,000", "1,000,000"])
    b.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    b.minorticks_off()
    b.set_xlabel("Flights scored (log scale)", fontsize=8, color=SOFT)
    b.set_title("(b) Scoring time (seconds, log scale)", fontsize=9, loc="left", color=INK)
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    for ax in (a, b):
        style(ax, "y")
    save(fig, "fig27_scalability_final")


def final_results():
    """All models on the final test, and the hybrid against XGBoost in every quarter of 2016."""
    base, last, early = (load(RICHER / f"{f}.json") for f in ("simple_baselines", "october_december_2016", "january_september_2016"))
    models = last["periods"]["2016_4"]["models"]
    rows = [("Logistic Regression", base["models"]["logistic_regression"], GRAY), ("Random Forest", base["models"]["random_forest"], GRAY), ("XGBoost", models["plain_xgboost"], GRAY),
            ("XGBoost half, all inputs", models["new_xgboost"], "#9cc4f3"), ("Transformer half, all inputs", models["new_transformer"], "#9cc4f3"), ("FlightFormer-Fusion", models["new_fusion"], BLUE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.9), layout="constrained", width_ratios=[1.25, 1])
    for i, (name, m, color) in enumerate(rows):
        a.barh(i, 100 * m["ap"], height=.62, color=color)
        a.annotate(f"{100 * m['ap']:.1f}", (100 * m["ap"], i), (3, 0), textcoords="offset points", va="center", fontsize=7.8, color=INK, fontweight="bold" if color == BLUE else "normal")
    a.set_yticks(range(len(rows)), [n for n, _, _ in rows])
    a.set_xlim(0, 74)
    a.set_xlabel("Average precision (%)", fontsize=8, color=SOFT)
    a.set_title("(a) Final test, October-December 2016", fontsize=9, loc="left", color=INK)
    style(a)
    for i, q in enumerate([*early["periods"].values(), *last["periods"].values()]):
        for k, color in (("plain_xgboost", GRAY), ("new_fusion", BLUE)):
            v = 100 * q["models"][k]["ap"]
            b.plot([i - .3, i + .3], [v, v], color=color, lw=3, solid_capstyle="round")
            b.annotate(f"{v:.1f}", (i, v), (0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=INK, fontweight="bold" if color == BLUE else "normal")
    b.set_xticks(range(4), ["Jan-Mar", "Apr-Jun", "Jul-Sep", "Oct-Dec"])
    b.margins(y=.14)
    b.set_title("(b) Every quarter of 2016 (%)", fontsize=9, loc="left", color=INK)
    b.legend(handles=[plt.Line2D([], [], color=c, lw=3, label=l) for c, l in ((GRAY, "XGBoost"), (BLUE, "FlightFormer-Fusion"))], loc="upper left", frameon=False, fontsize=7.5, handlelength=1.2)
    style(b, "y")
    save(fig, "fig28_results_final")


def final_ablation():
    """What the hybrid loses without each group of the inputs added last."""
    names = {"current inputs only": "All of these groups", "without weather and forecasts": "Weather and forecasts", "without delay history": "Longer delay history", "without airport load": "Airport load", "without aircraft timing": "Aircraft timing"}
    tests = sorted(load(RICHER / "ablation.json")["tests"]["last"]["ap"], key=lambda t: t["difference"])
    fig, ax = plt.subplots(figsize=(5.2, 2.7), layout="constrained")
    for i, t in enumerate(tests):
        low, mid, high = (100 * v for v in (t["ci95"][0], t["difference"], t["ci95"][1]))
        ax.plot([low, high], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter(mid, i, s=38, color=BLUE, zorder=3)
        ax.annotate(f"{mid:.2f}", (mid, i), (0, 6), textcoords="offset points", ha="center", fontsize=7.8, color=INK)
    ax.set_yticks(range(len(tests)), [names[t["comparison"].split(" - ")[1]] for t in tests])
    ax.set_ylim(-.5, len(tests) - .4)
    ax.axvline(0, color=SOFT, lw=.8)
    ax.set_xlabel("Average precision points lost without the group (95% interval)", fontsize=8, color=SOFT)
    style(ax)
    save(fig, "fig29_ablation_final")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "text.color": INK})
    data = load(FINAL / "unseen.json")
    old, new = data["november_december"], data["unseen_2016"]
    architecture()
    results(old, new)
    confusion(new)
    sensitivity()
    shap()
    ablation(old, new)
    scalability()
    weights()
    fusion_shap()
    curves()
    subgroups()
    swarm()
    settings()
    two_tests()
    pipeline()
    two_fusions()
    efficiency()
    disagreement()
    three_tests()
    richer()
    architecture(final=True)
    pipeline(final=True)
    ablation_and_speed()
    swarm(final=True)
    final_sensitivity()
    confusion(new, final=True)
    final_scalability()
    final_results()
    final_ablation()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
