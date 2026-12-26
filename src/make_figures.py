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
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, SOFT, GRID, GRAY = "#191919", "#5c5c5c", "#e4e4e4", "#b5b5b5"
WIDE = 7.16  # IEEE two-column width in inches
load = lambda p: json.loads(Path(p).read_text())
NAMES = dict(fusion="Fusion", combined="FlightFormer-GA + Transformer", transformer="FT-Transformer", xgboost_sequence="XGBoost + sequences", hybrid="Stacked hybrid (no GA)",
             hybrid_ga="FlightFormer-GA", lightgbm="LightGBM", xgboost="XGBoost", hybrid_ga_no_temporal="FlightFormer-GA, no temporal", xgboost_ga="XGBoost + GA")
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


def architecture():
    fig, ax = plt.subplots(figsize=(WIDE, 4.5))
    ax.set(xlim=(0, 100), ylim=(0, 63))
    ax.axis("off")

    def box(x, y, w, h, title, text="", edge=GRAY, fill="#f6f7f9"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.1))
        ax.text(x + w / 2, y + h - (2.6 if text else h / 2), title, ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)
        if text:
            ax.text(x + w / 2, (y + y + h - 3.6) / 2, text, ha="center", va="center", fontsize=7, color=SOFT, linespacing=1.35)

    def arrow(*points):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot(*zip(a, b), color=SOFT, lw=1.1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=9, color=SOFT, lw=1.1, shrinkA=0, shrinkB=0))

    box(1, 24, 17, 15, "Flight records", "2015 (Kaggle/BTS)\n5.7 M flights\n2016 kept unseen")
    box(23, 43, 23, 17, "Schedule and history", "Calendar, route, congestion\nDelay rates by airline, airport,\nroute and flight number")
    box(23, 23, 23, 17, "Live state, 2 h before", "Delays and overdue flights at\nboth airports and the airline\nDelay carried by the aircraft")
    box(23, 3, 23, 17, "Sequences", "Aircraft's last 4 flights\nAirport's last 4 hours\n(late aircraft swaps hidden)")
    tint = "#e9f2fd"
    box(53, 7, 21, 25, "FT-Transformer", "Category and numeric tokens\nTemporal attention over\nthe sequences\nLearns 15/30/60 min delay\nand delay length", BLUE, tint)
    box(53, 47, 21, 12, "GA selection", "106 inputs reduced to 46")
    box(80, 47, 18, 12, "XGBoost", "Stacked classifier")
    box(80, 33, 18, 8.5, "FlightFormer-GA", "Proposed hybrid", ORANGE, "#fef0e8")
    box(80, 18, 18, 9, "XGBoost", "Inputs + sequences")
    box(80, 3, 18, 9, "Fusion", "Average of the two", ORANGE, "#fef0e8")
    for y in (51.5, 31.5, 11.5):
        arrow((18, 31.5), (20.5, 31.5), (20.5, y), (23, y)) if y != 31.5 else arrow((18, 31.5), (23, 31.5))
    ax.plot([46, 49.5], [51.5, 51.5], color=SOFT, lw=1.1)
    ax.plot([46, 49.5], [31.5, 31.5], color=SOFT, lw=1.1)
    ax.plot([49.5, 49.5], [19.5, 53], color=SOFT, lw=1.1)
    arrow((49.5, 53), (53, 53))
    arrow((49.5, 19.5), (53, 19.5))
    arrow((46, 9.5), (53, 9.5))
    arrow((63.5, 32), (63.5, 47))
    ax.text(64.5, 39.5, "4 delay outputs", fontsize=7, color=SOFT, va="center")
    arrow((74, 53), (80, 53))
    arrow((89, 47), (89, 41.5))
    arrow((89, 18), (89, 12))
    arrow((74, 9.5), (80, 9.5))
    arrow((49.5, 43.5), (77, 43.5), (77, 24.5), (80, 24.5))
    arrow((49.7, 9.5), (49.7, 4.6), (77, 4.6), (77, 20), (80, 20))
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "fig1_architecture")


def results(old, new):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.5), width_ratios=(1, 1.02))
    order = sorted(NAMES, key=lambda k: new["models"][k]["ap"])
    for i, k in enumerate(order):
        x, y = new["models"][k]["ap"] * 100, old["models"][k]["ap"] * 100
        a.plot([x, y], [i, i], color=GRID, lw=2, zorder=1)
        a.scatter(y, i, s=34, color=GRAY, zorder=2, label="Nov-Dec 2015" if i == 0 else None)
        a.scatter(x, i, s=38, color=BLUE, zorder=3, label="Jan-Mar 2016 (unseen)" if i == 0 else None)
        if k in ("fusion", "hybrid_ga", "xgboost"):
            a.text(x - .3, i, f"{x:.1f}", ha="right", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=8)
    a.set_xlim(60.4, 67)
    a.set_xlabel("Average precision (%)", fontsize=8, color=SOFT)
    a.set_title("Average precision", fontsize=9, loc="left", color=INK)
    style(a)
    a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.3, -.16), ncol=2, handletextpad=.2, columnspacing=1)
    keep = [("fusion", "hybrid_ga"), ("fusion", "xgboost_sequence"), ("fusion", "transformer"), ("hybrid_ga", "xgboost"), ("hybrid_ga", "lightgbm"), ("hybrid_ga", "hybrid"), ("hybrid_ga", "transformer")]
    rows = {r["comparison"]: r for r in new["significance"]["ap"]}
    for i, (x, y) in enumerate(reversed(keep)):
        r = rows[f"{x} - {y}"]
        low, high = (v * 100 for v in r["ci95"])
        b.plot([low, high], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        b.scatter(r["difference"] * 100, i, s=34, color=BLUE, zorder=3)
        b.text(1.28, i, f"{r['p_holm']:.3f}", fontsize=7.5, color=SOFT, va="center")
    b.text(1.28, len(keep) - .35, "Adj. p", fontsize=7.5, color=INK, va="center")
    b.axvline(0, color=SOFT, lw=1)
    b.set_yticks(range(len(keep)), [f"{NAMES[x]}\nvs {NAMES[y]}" for x, y in reversed(keep)], fontsize=7.5)
    b.set_xlim(-.85, 1.75)
    b.set_xticks([-.5, 0, .5, 1])
    b.set_xlabel("Points, 95% interval (2016)", fontsize=8, color=SOFT)
    b.set_title("Paired differences", fontsize=9, loc="left", color=INK)
    style(b)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig2_results")


def confusion(new):
    c = new["models"]["fusion"]["points"]["best_f1"]
    cells = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    share = cells / cells.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#e9f2fd", "#1757ac"]), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i, j]:,}\n{share[i, j]:.0%} of row", ha="center", va="center", fontsize=8.5, color="white" if share[i, j] > .55 else INK)
    ax.set_xticks([0, 1], ["Predicted on time", "Predicted delayed"], fontsize=8)
    ax.set_yticks([0, 1], ["On time", "Delayed"], fontsize=8)
    ax.set_title("Fusion model, January-March 2016", fontsize=9, loc="left", color=INK)
    ax.tick_params(length=0, colors=SOFT)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    save(fig, "fig3_confusion_matrix")


def sensitivity():
    size, ga, tf = load(FINAL / "size_sensitivity.json"), load(FINAL / "ga_sensitivity.json"), load("results/two_hour_clean/flightformer2_search.json")["trials"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.1), width_ratios=(1, .9, 1.05))
    a = axes[0]
    for key, color, up in (("hybrid_ga", ORANGE, 5), ("hybrid", AQUA, -9), ("xgboost", BLUE, 5)):
        r = sorted((v["rows"], v["october_ap"] * 100) for v in size if v["model"] == key)
        a.plot([x / 1e6 for x, _ in r], [y for _, y in r], "o-", color=color, lw=2, ms=4.5, label=dict(hybrid_ga="FlightFormer-GA", hybrid="Stacked, no GA", xgboost="XGBoost")[key])
    a.set_xlabel("Training flights (millions)", fontsize=8, color=SOFT)
    a.set_ylabel("October AP (%)", fontsize=8, color=SOFT)
    a.set_title("(a) Training size", fontsize=9, loc="left", color=INK)
    a.legend(fontsize=7.2, frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0))
    a.set_ylim(51.5, 56.5)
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
    rows = [json.loads(line) for line in Path("results/two_hour/final/scaling.jsonl").read_text().splitlines()]
    colors = dict(xgboost=BLUE, transformer=ORANGE, hybrid_ga=AQUA, lightgbm=YELLOW, hybrid=MAGENTA)
    names = dict(xgboost="XGBoost", lightgbm="LightGBM", hybrid="Stacked, no GA", hybrid_ga="FlightFormer-GA", transformer="FT-Transformer")
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.9))
    for ax, key, title, unit in zip(axes, ("train_seconds", "inference_seconds_200k", "peak_mb"), ("(a) Training time", "(b) Scoring 200,000 flights", "(c) Peak memory"), ("Seconds (log scale)", "Seconds (log scale)", "MiB")):
        for k, marker in zip(colors, "osD^v"):
            r = sorted((v["rows"] / 1e6, v[key]) for v in rows if v["model"] == k)
            ax.plot(*zip(*r), marker=marker, color=colors[k], lw=1.8, ms=4.5, label=names[k])
        if key != "peak_mb":
            ax.set_yscale("log")
        ax.set_xlabel("Training flights (millions)", fontsize=8, color=SOFT)
        ax.set_ylabel(unit, fontsize=8, color=SOFT)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        style(ax, "y")
        ax.minorticks_off()
    axes[2].set_ylim(0)
    fig.tight_layout(w_pad=1)
    fig.subplots_adjust(bottom=.27)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=7.8, frameon=False)
    save(fig, "fig7_scalability")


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
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
