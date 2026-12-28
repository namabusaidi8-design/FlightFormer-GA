"""Write CORRECTED_RESULTS.md from the saved JSON files."""
import json
from pathlib import Path

F, OLD = Path("results/two_hour_clean/final"), Path("results/two_hour/final")
load = lambda p: json.loads(Path(p).read_text())
NAMES = dict(xgboost="XGBoost", lightgbm="LightGBM", xgboost_ga="XGBoost + GA", xgboost_sequence="XGBoost + sequence columns", transformer="FT-Transformer (temporal attention)",
             hybrid="Transformer + XGBoost (stacked)", hybrid_ga="FlightFormer-GA (stacked + GA)", hybrid_ga_no_temporal="FlightFormer-GA without temporal attention", combined="FlightFormer-GA + Transformer",
             fusion="**FlightFormer-Fusion (proposed hybrid)**", xgboost_no_aircraft="XGBoost without aircraft inputs")
SHORT = {k: v.strip("*").split(":")[0].split(" (")[0] for k, v in NAMES.items()}


def table(models):
    rows = ["| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | AP without suspect flights |", "|---|---|---|---|---|---|---|---|"]
    for k, label in NAMES.items():
        m, b = models[k], models[k]["points"]["best_f1"]
        rows.append(f"| {label} | {m['ap']:.2%} | {m['roc_auc']:.2%} | {b['precision']:.2%} | {b['recall']:.2%} | {b['f1']:.2%} | {b['accuracy']:.2%} | {m['without_suspects']['ap']:.2%} |")
    return "\n".join(rows)


def tests(sig):
    rows = ["| Comparison | AP difference (95% interval) | p | Adjusted p | F1 difference (95% interval) | p | Adjusted p |", "|---|---|---|---|---|---|---|"]
    show = lambda p: "<0.001" if p < .001 else f"{p:.3f}"
    cell = lambda r: f"{r['difference'] * 100:+.2f} ({r['ci95'][0] * 100:+.2f} to {r['ci95'][1] * 100:+.2f}) | {show(r['p'])} | {show(r['p_holm'])}"
    for a, f in zip(sig["ap"], sig["f1"]):
        x, y = a["comparison"].split(" - ")
        rows.append(f"| {SHORT[x]} vs {SHORT[y]} | {cell(a)} | {cell(f)} |")
    return "\n".join(rows)


def points(m):
    rows = ["| Threshold | Delays caught | Missed | False alarms | Correct on-time | Precision | Recall | F1 | Accuracy |", "|---|---|---|---|---|---|---|---|---|"]
    for k, l in (("best_f1", "Best F1"), ("recall_focused_f2", "Recall-focused"), ("most_accurate", "Most accurate")):
        c = m["points"][k]
        rows.append(f"| {l} | {c['TP']:,} | {c['FN']:,} | {c['FP']:,} | {c['TN']:,} | {c['precision']:.1%} | {c['recall']:.1%} | {c['f1']:.1%} | {c['accuracy']:.1%} |")
    return "\n".join(rows)


def study():
    """Sections written from results/two_hour_clean/fusion."""
    G = Path("results/two_hour_clean/fusion")
    pct = lambda v: f"{100 * v:.2f}%"
    show = lambda p: "<0.001" if p < .001 else f"{p:.3f}"
    parts = {"november_december": "Nov-Dec 2015", "unseen_2016": "Jan-Mar 2016"}
    line = lambda label, r: f"| {label} | {pct(r['ap'])} | {pct(r['roc_auc'])} | {pct(r['precision'])} | {pct(r['recall'])} | {pct(r['f1'])} | {pct(r['accuracy'])} |"
    head = "| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy |\n|---|---|---|---|---|---|---|\n"

    def tests(data, names):
        rows = ["| Period | Comparison | AP difference (95% interval) | Adjusted p | F1 difference (95% interval) | Adjusted p |", "|---|---|---|---|---|---|"]
        cell = lambda r: f"{100 * r['difference']:+.2f} ({100 * r['ci95'][0]:+.2f} to {100 * r['ci95'][1]:+.2f}) | {show(r['p_holm'])}"
        for part, label in parts.items():
            for a, f in zip(data[part]["ap"], data[part]["f1"]):
                x, y = a["comparison"].split(" - ")
                rows.append(f"| {label} | {names[x]} vs {names[y]} | {cell(a)} | {cell(f)} |")
        return "\n".join(rows)

    N = dict(SHORT, fusion="FlightFormer-Fusion", average="Fusion without sequence columns", adaptive="Adaptive fusion")
    weights, extra, adaptive, blind, base, seeds, sizes, shap = (load(G / f"{n}.json") for n in ("weights", "extra_tests", "adaptive", "no_aircraft", "baselines", "seeds", "sizes", "group_shap"))
    cost = {(r["model"], r["rows"]): r for r in map(json.loads, (OLD / "scaling.jsonl").read_text().splitlines() + (G / "scaling.jsonl").read_text().splitlines())}
    groups = dict(aircraft="Aircraft's earlier flights", airline_history="Airline and flight delay history", schedule="Schedule and calendar", network_now="Airline and network delays now", origin_now="Origin airport delays now",
                  destination_now="Destination airport delays now", destination_history="Destination and route history", origin_history="Origin airport history")
    text = ["""## Further evidence for FlightFormer-Fusion

These checks were run **after** the 2016 test, so their 2016 numbers are exploratory. Every choice used October 2015 only.

### Fusion weight

| Transformer share | October AP | October F1 | Nov-Dec AP | 2016 AP | 2016 F1 |
|---|---|---|---|---|---|"""]
    text += [f"| {r['transformer_share']:.0%} | {pct(r['october']['ap'])} | {pct(r['october']['f1'])} | {pct(r['november_december']['ap'])} | {pct(r['unseen_2016']['ap'])} | {pct(r['unseen_2016']['f1'])} |" for r in weights]
    m = adaptive["october_mean"]
    text += [f"""
Equal weights were fixed first. October confirms them: AP peaks at 50%.

### Direct tests against the standard baselines

{tests(extra, N)}

Holm's method is applied within each period and measure.

### Adaptive fusion (tested, not adopted)

A gate chose the weight for each flight from the aircraft's state, airport disruption, flight history and how much the two models disagreed. On held-out October weeks it matched equal
weights ({pct(m['adaptive'])} vs {pct(m['equal'])} mean AP), and on 2016 it was level too ({pct(adaptive['report']['unseen_2016']['ap'])} vs {pct(weights[5]['unseen_2016']['ap'])}). An earlier version of this file gave 62.67%
for 2016. That was wrong: the gate received its 2016 inputs in a different column order from training. No other model was affected. A larger test of gates follows below. The simpler fixed average was kept.

### Without any aircraft information (January-March 2016)

{head}""" + "\n".join(line(N[k], blind["models"][k]["unseen_2016"]) for k in ("xgboost", "xgboost_sequence", "transformer", "fusion")) + f"""

{tests(blind["tests"], N)}

If the aircraft is not known two hours ahead, scores fall sharply. Fusion keeps its AP advantage but not its F1 advantage.

### Random Forest and Logistic Regression (January-March 2016)

{head}""" + line("Logistic Regression", base["logistic_regression"]["unseen_2016"]) + "\n" + line("Random Forest", base["random_forest"]["unseen_2016"]) + f"""

Both were trained on a random {base['random_forest']['train_rows']:,} flights because of memory limits, so they had less data than the other models.

### Random seeds

| Seed (both parts) | XGBoost + sequences, 2016 AP | FT-Transformer, 2016 AP | FlightFormer-Fusion, 2016 AP | Fusion, Nov-Dec AP |
|---|---|---|---|---|"""]
    text += [f"| {s} | {pct(v['xgboost_sequence']['unseen_2016']['ap'])} | {pct(v['transformer']['unseen_2016']['ap'])} | {pct(v['fusion']['unseen_2016']['ap'])} | {pct(v['fusion']['november_december']['ap'])} |" for s, v in seeds.items()]
    text += ["""
### Training size and cost of the complete fusion model

| Training flights | XGBoost + sequences, 2016 AP | FT-Transformer, 2016 AP | Fusion, 2016 AP | Fusion, 2016 F1 | Fusion training time | Fusion scoring, flights per second | Peak memory |
|---|---|---|---|---|---|---|---|"""]
    full = max(r for k, r in cost if k == "transformer")
    for r in sizes:
        rows = r["rows"] if r["rows"] < 4_000_000 else full
        near = lambda k: min((v for (n, _), v in cost.items() if n == k), key=lambda v: abs(v["rows"] - rows))
        x, t = near("xgboost_sequence"), near("transformer")
        train = x["train_seconds"] + (t["train_seconds"] if r["transformer_seconds"] != r["transformer_seconds"] else r["transformer_seconds"])
        text.append(f"| {r['rows']:,} | {pct(r['models']['xgboost_sequence']['unseen_2016']['ap'])} | {pct(r['models']['transformer']['unseen_2016']['ap'])} | {pct(r['models']['fusion']['unseen_2016']['ap'])} | {pct(r['models']['fusion']['unseen_2016']['f1'])} | {train / 60:.0f} min | {200_000 / (x['inference_seconds_200k'] + t['inference_seconds_200k']):,.0f} | {max(x['peak_mb'], t['peak_mb']):,.0f} MiB |")
    x = cost["xgboost", max(r for k, r in cost if k == "xgboost")]
    text.append(f"""
Fusion trains and runs both models one after the other, so times add up and memory is the larger of the two. Plain XGBoost takes {x['train_seconds'] / 60:.0f} minutes to train on the full data.
Measured on 2 CPU cores. The full-size Transformer time is extrapolated from 200 steps; two complete runs on the full data both took 28 minutes.

### What drives the whole fusion model (Shapley values by input group)

| Input group | Fusion | XGBoost part | Transformer part |
|---|---|---|---|""")
    text += [f"| {groups[k]} | {v['fusion']:.3f} | {v['xgboost']:.3f} | {v['transformer']:.3f} |" for k, v in sorted(shap["groups"].items(), key=lambda kv: -kv[1]["fusion"])]
    text.append(f"\nExact Shapley values over eight input groups, for {shap['flights']} October flights against {shap['background']} background flights (mean absolute effect, log-odds).\n")
    return "\n".join(text)


G = Path("results/two_hour_clean/fusion")


def second_round(pct):
    """Tests added on 26 December: calibration, gates, team ideas, ablation, settings and the second unseen period."""
    if not (G / "ablation.json").exists():
        return ""
    gate, team, ab = (load(G / f"{n}.json") for n in ("gate", "team_ideas", "ablation"))
    show = lambda p: "<0.001" if p <= .001 else f"{p:.3f}"
    plus = lambda r: f"{100 * r['difference']:+.2f} ({100 * r['ci95'][0]:+.2f} to {100 * r['ci95'][1]:+.2f})"
    out = ["## Second round of checks\n\nJanuary-March 2016 numbers in this part are exploratory. Choices used 2015 only.\n"]
    label = dict(equal="Equal weights (kept)", platt_each_then_equal="Sigmoid calibration, then average", platt_after_fusion="Average, then sigmoid calibration", isotonic_each_then_equal="Isotonic calibration, then average",
                 isotonic_after_fusion="Average, then isotonic calibration", best_fixed_weight=f"Best fixed weight ({gate['fixed_weight']:.0%} Transformer)", gate_logistic="Adaptive gate, logistic", gate_network_8="Adaptive gate, network with 8 units",
                 gate_network_16="Adaptive gate, network with 16 units", gate_network_32="Adaptive gate, network with 32 units", gate_no_context="Adaptive gate, no flight context")
    out += ["### Calibration and adaptive gates\n\nEverything here was fitted on July-September 2015, using scores from models trained on January-June only. Gate inputs exclude anything that depends on the aircraft.\n",
            "| Way of combining the two models | October AP | 2016 AP | 2016 log loss | 2016 Brier score |\n|---|---|---|---|---|"]
    out += [f"| {label[k]} | {pct(v['october']['ap'])} | {pct(v['unseen_2016']['ap'])} | {v['unseen_2016']['log_loss']:.4f} | {v['unseen_2016']['brier']:.4f} |" for k, v in gate["models"].items()]
    out += ["\nNothing beats equal weights on October. The probabilities are already close to right, though they run slightly low for risky flights in 2016.\n"]
    if (G / "hybrid_compare.json").exists():
        four, search, deep = (load(G / f"hybrid_{n}.json") for n in ("compare", "adaptive", "feature"))
        label = dict(fixed="Fixed 50-50 average (kept)", optimised="Best fixed weight", adaptive="Adaptive: a network picks the weight for each flight", feature="Feature-level: Transformer's hidden layer into XGBoost", feature_and_transformer="Feature-level, then averaged with the Transformer")
        test = {r["comparison"]: r for r in four["tests"]["unseen_2016"]["ap"]}
        out += ["### Four ways to build the hybrid (`src/fusion_modes.py`)\n", "| Hybrid | October AP | Nov-Dec AP | 2016 AP | 2016 F1 | 2016 AP difference from the kept model |\n|---|---|---|---|---|---|"]
        out += [f"| {label[k]} | {pct(v['october']['ap'])} | {pct(v['november_december']['ap'])} | {pct(v['unseen_2016']['ap'])} | {pct(v['unseen_2016']['f1'])} | {plus(test[k + ' - fixed']) if k + ' - fixed' in test else '-'} |" for k, v in four["models"].items()]
        c, spread = search["chosen"], [r["october_ap"] for r in search["trials"]]
        out += [f"\n**Gate search:** {len(spread)} networks with 1-2 hidden layers, 16-64 units and dropout 0-0.3. October AP ranged only from {pct(min(spread))} to {pct(max(spread))}. The simplest of the best has {c['layers']} hidden layer{'s' if c['layers'] > 1 else ''} of {c['units']} units and "
                f"dropout {c['dropout']}. No network ignored one expert: the Transformer's weight stayed between {c['transformer_share_5_50_95'][0]:.0%} and {c['transformer_share_5_50_95'][2]:.0%} for 90% of October flights, and {pct(c['saturated'])} of weights were near 0 or 1.\n",
                "**Feature-level versions** (October AP). *Separate*: the Transformer learned from January-June and XGBoost from July-September, so no flight taught both. *Shared*: both learned from January-September.\n", "| Design | Embedding | Training flights | October AP |\n|---|---|---|---|"]
        out += [f"| {r['design'].capitalize()} | {r['embedding']} | {r['train_rows']:,} | {pct(r['october_ap'])} |" for r in deep["trials"]] + [""]
    label = dict(fusion="FlightFormer-Fusion (kept)", three_transformers="Three Transformer seeds averaged", three_of_both="Three seeds of both parts", probability_fusion=f"Weighted average of probabilities ({team['probability_weight']:.0%} Transformer)",
                 lightgbm_sequence="LightGBM + sequences, alone", lightgbm_fusion="LightGBM in place of XGBoost", xgb_lgb_transformers="Seven models averaged")
    out += ["### Bigger averages and LightGBM with sequences\n", "| Model | October AP | Nov-Dec AP | 2016 AP | 2016 F1 |\n|---|---|---|---|---|"]
    out += [f"| {label[k]} | {pct(v['october']['ap'])} | {pct(v['november_december']['ap'])} | {pct(v['unseen_2016']['ap'])} | {pct(v['unseen_2016']['f1'])} |" for k, v in team["models"].items()]
    out += ["\nSeven models add about 0.2 AP points. That is statistically clear but too small to justify the extra cost and complexity.\n"]
    label = dict(fusion="FlightFormer-Fusion", no_temporal_attention="Without temporal attention", no_sequences_anywhere="Without attention or sequence columns", xgboost_sequence="Without the Transformer", transformer="Without XGBoost", xgboost="Plain XGBoost")
    test = {r["comparison"].split(" - ")[1]: r for r in ab["tests"]["unseen_2016"]["ap"]}
    out += ["### Ablation of the final model (January-March 2016)\n", "| Version | AP | F1 | Full model's AP lead (95% interval) | Holm p |\n|---|---|---|---|---|"]
    out += [f"| {label[k]} | {pct(v['unseen_2016']['ap'])} | {pct(v['unseen_2016']['f1'])} | " + (f"{plus(test[k])} | {show(test[k]['p_holm'])} |" if k in test else "- | - |") for k, v in ab["models"].items()]
    spans = [r for v in ab["block_lengths"].values() for r in v["unseen_2016"] if r["comparison"] == "fusion - xgboost"]
    out += [f"\nThe lead over XGBoost does not depend on the block length used in the test: with blocks of 1, 3, 7 or 14 days its lower limit stays at or above {min(100 * r['ci95'][0] for r in spans):.2f} points.\n"]
    rows = load(G / "subgroups.json")
    out += [f"### Airlines, airports, months and times of day\n\nFlightFormer-Fusion has a higher AP than XGBoost in {sum(r['fusion'] > r['xgboost'] for r in rows)} of {len(rows)} groups, and beats both of its own parts in "
            f"{sum(r['fusion'] > max(r['xgboost_sequence'], r['transformer']) for r in rows)} (January-March 2016, groups above 5,000 flights).\n", "| Group | Flights | Delayed | XGBoost AP | Fusion AP |\n|---|---|---|---|---|"]
    out += [f"| {r['kind'].capitalize()}: {r['group']} | {r['flights']:,} | {pct(r['delayed'])} | {pct(r['xgboost'])} | {pct(r['fusion'])} |" for r in rows]
    cases = load(G / "examples.json")["cases"]
    name = dict(fixes_transformer="Delay caught by XGBoost and Fusion, missed by the Transformer", fixes_xgboost="Delay caught by the Transformer and Fusion, missed by XGBoost", misses_delay="Delay missed by all three", false_alarm="False alarm from all three")
    out += ["\n### Where Fusion helps and where it fails (November-December 2015)\n", "| Case | Flights | Example: XGBoost | Example: Transformer | Example: Fusion |\n|---|---|---|---|---|"]
    out += [f"| {name[k]} | {v['count']:,} | {pct(v['xgboost'])} | {pct(v['transformer'])} | {pct(v['fusion'])} |" for k, v in cases.items()]
    out += ["\nThe last three columns are predicted delay probabilities for one randomly chosen flight.\n"]
    if (G / "lengths.json").exists():
        out += ["### Sequence length (XGBoost on one million flights, October 2015)\n", "| Earlier flights of the aircraft | Airport hours | October AP | October F1 |\n|---|---|---|---|"]
        out += [f"| {r['legs']} | {r['hours']} | {pct(r['october_ap'])} | {pct(r['october_f1'])} |" for r in load(G / "lengths.json")]
        out += [""]
    if (G / "retune.json").exists():
        out += ["### Transformer settings on the corrected data (trained on 500,000 flights from January-June, scored on July)\n", "| Setting changed | Seed | July AP |\n|---|---|---|"]
        out += [f"| {r['label']} | {r['seed']} | {pct(r['july_ap'])} |" for r in load(G / "retune.json")]
        out += [""]
    return "\n".join(out)


def selective(pct):
    """Running the Transformer on uncertain flights only."""
    folder = G.parent / "selective"
    if not (folder / "speed.json").exists():
        return ""
    d, fast = load(folder / "scores.json"), load(folder / "speed.json")
    slow = fast["100"]["seconds_per_100k"]
    out = ["## First Selective Fusion test (distance rule only, April-June 2016)\n\nKept for the record. The section above repeats it with a fairer design. XGBoost scores every flight. Only flights whose score is close to the alert cutoff also go through the Transformer. "
           "The boundary and thresholds come from October 2015. Times are the median of five real runs on 100,000 flights (2 CPU cores), including reading the prepared inputs. Peak memory was about "
           f"{max(r['peak_mib'] for r in fast.values()):,.0f} MiB for every setting, because both models stay loaded.\n",
           "| October target | Flights sent to the Transformer | AP | F1 | Accuracy | AP if chosen at random | Seconds per 100,000 flights | Speed vs full Fusion |\n|---|---|---|---|---|---|---|---|"]
    for k, r in d["shares"].items():
        m, pick = r["april_june_2016"], r.get("random_april_june")
        name = {"0": "0% (XGBoost + sequences)", "100": "100% (full Fusion)"}.get(k, k + "%")
        out.append(f"| {name} | {pct(m['share_routed'])} | {pct(m['ap'])} | {pct(m['f1'])} | {pct(m['accuracy'])} | {pct(pick['ap'][0]) if pick else '-'} | {fast[k]['seconds_per_100k']:.1f} | {slow / fast[k]['seconds_per_100k']:.1f}x |")
    out += ["\n- **F1 is kept from 10% upwards**, because only flights near the cutoff can change from alert to no alert.\n- **AP falls a little**, because AP also depends on the order of the other flights.\n"
            "- The rule set before the run asked for October AP and F1 within 0.10 points of full Fusion. No partial setting met it, so **full Fusion stays the main model**.\n"
            "- No setting met all four targets proposed for January-March 2016 (63% AP, 56% F1, at most 20% of flights, at most 5 times the time of XGBoost).\n"]
    return "\n".join(out)


def evidence(pct):
    """Third round: last unseen period, disagreement, routing rules and paired timing."""
    folder = G.parent / "evidence"
    if not (folder / "timing.json").exists():
        return "", ""
    who, route, speed = (load(folder / f"{n}.json") for n in ("disagreement", "routing", "timing"))
    show = lambda p: "<0.001" if p <= .001 else f"{p:.3f}"
    first = ""
    if (folder / "july_september_2016.json").exists():
        d = load(folder / "july_september_2016.json")
        names = dict(xgboost="XGBoost", lightgbm="LightGBM", xgboost_sequence="XGBoost + sequences", transformer="FT-Transformer", hybrid_ga="FlightFormer-GA", fusion="**FlightFormer-Fusion**",
                     selective_bands_50="Selective Fusion, score bands, 50% budget", selective_bands_10="Selective Fusion, score bands, 10% budget", selective_distance_50="Selective Fusion, distance rule, 50% budget", selective_distance_10="Selective Fusion, distance rule, 10% budget")
        out = [f"## Third unseen test: July-September 2016\n\n{d['rows']:,} flights, {pct(d['delayed'])} delayed. Scored once under `VALIDATION_PLAN_JUL_SEP_2016.md`, which was committed before these files were opened. Models, routing rules and thresholds were frozen on 2015 data.\n",
               "| Model | Flights sent to the Transformer | AP | ROC-AUC | Precision | Recall | F1 | Accuracy |\n|---|---|---|---|---|---|---|---|"]
        for k, n in names.items():
            m = d["models"][k]
            sent = pct(m["share_routed"]) if "share_routed" in m else "100%" if k in ("fusion", "transformer", "hybrid_ga") else "0%"
            out.append(f"| {n} | {sent} | " + " | ".join(pct(m[c]) for c in ("ap", "roc_auc", "precision", "recall", "f1", "accuracy")) + " |")
        out += [f"\nAlways predicting \"on time\" gives {pct(1 - d['delayed'])} accuracy. Random routing of the same number of flights gives {pct(d['random_routing']['50']['ap_mean'])} AP at the 50% budget and {pct(d['random_routing']['10']['ap_mean'])} at 10% (ten seeds).\n",
                "| Planned comparison | AP difference (95% interval) | Holm p | F1 difference | Holm p |\n|---|---|---|---|---|"]
        for a, f in zip(d["significance"]["ap"], d["significance"]["f1"]):
            u, v = (names[k].strip("*") for k in a["comparison"].split(" - "))
            out.append(f"| {u} vs {v} | {100 * a['difference']:+.3f} ({100 * a['ci95'][0]:+.3f} to {100 * a['ci95'][1]:+.3f}) | {show(a['p_holm'])} | {100 * f['difference']:+.3f} | {show(f['p_holm'])} |")
        verdict = "**meets**" if d["selective_equivalent"] else "**does not meet**"
        out.append(f"\nSelective Fusion with score bands at the 50% budget {verdict} the test set beforehand: the lower end of its AP difference from full Fusion must be above -0.10 points.\n")
        out.append("- **Fusion beats XGBoost by about one AP point for the third time.** Its lead over XGBoost with sequences is about 0.5 points, and over the Transformer 0.3.\n"
                   "- **Selective Fusion at the 50% budget is as good as full Fusion in practice.** On these dates it sent 67% of flights to the Transformer, more than the 50% planned, because more flights had high scores. The speed-up would be smaller than the 1.7x measured on April-June flights.\n"
                   "- At the 10% budget the score-band rule has a higher AP than the distance rule but a lower F1, so neither is better on both.\n")
        first = "\n".join(out) + "\n"
    periods = dict(october="October 2015", november_december="Nov-Dec 2015", unseen_2016="Jan-Mar 2016", april_june_2016="Apr-Jun 2016")
    data = {periods[p]: r for p, r in who["periods"].items()}
    if first:
        data["Jul-Sep 2016"] = d["disagreement"]
    out = ["## Where Fusion helps\n\nXGBoost here is the version with sequences, the one inside Fusion. Each model uses its own October threshold.\n",
           "| Period | Models agree | Delays newly caught | Delays newly missed | False alarms removed | False alarms added | Net fewer errors |\n|---|---|---|---|---|---|---|"]
    out += [f"| {p} | {pct(r['agree'])} | " + " | ".join(f"{r['fusion_vs_xgboost'][k]:,}" for k in ("delays_rescued", "delays_newly_missed", "false_alarms_removed", "false_alarms_added", "net_fewer_errors")) + " |" for p, r in data.items()]
    out += ["\nThe two models make the same decision on about 95% of flights, so Fusion can only change a few. **At a fixed threshold it does not always make fewer errors.** In 2015 it mainly removed false alarms. In January-June 2016 it caught more delays but gave more false alarms. In July-September 2016 it again mainly removed false alarms.\n",
            "**October 2015, by which model is right:**\n", "| Group | Delayed flights | Fusion right | On-time flights | Fusion right |\n|---|---|---|---|---|"]
    label = dict(both_correct="Both right", only_xgboost="Only XGBoost right", only_transformer="Only the Transformer right", both_wrong="Both wrong")
    out += [f"| {label[k]} | {v['delayed']['flights']:,} | {v['delayed']['fusion_correct']:,} | {v['on_time']['flights']:,} | {v['on_time']['fusion_correct']:,} |" for k, v in who["periods"]["october"]["groups"].items()]
    out += ["\n**Same number of flights checked (April-June 2016).** This removes the effect of the threshold. The budgets are examples, not real staffing.\n", "| Checked each day | XGBoost + sequences | FT-Transformer | Fusion |\n|---|---|---|---|"]
    out += [f"| {k} per 1,000 | " + " | ".join(f"{v[m]['delays_found']:,} delays ({pct(v[m]['precision'])} right)" for m in ("xgboost", "transformer", "fusion")) + " |" for k, v in who["alert_budget"]["april_june_2016"].items()]
    out += ["\n**October groups chosen before looking:**\n", "| Group | Flights | Delayed | XGBoost AP | Fusion AP | Net fewer errors per 10,000 |\n|---|---|---|---|---|---|"]
    out += [f"| {k} | {v['flights']:,} | {pct(v['delayed'])} | {pct(v['xgboost_ap'])} | {pct(v['fusion_ap'])} | {v['net_fewer_errors_per_10000']:+.0f} |" for k, v in who["october_groups"].items()]
    out += ["\n## Selective Fusion: two routing rules\n\nXGBoost scores every flight. The rule then picks which flights also go to the Transformer, using only the XGBoost score.\n",
            "- **Distance rule:** flights closest to the alert threshold (measured in log-odds) go first.\n- **Score-band rule:** scores are split into ten bands. Bands where Fusion reduced the squared error most go first, then distance.\n",
            f"Both rules, their cutoffs and the thresholds were learned on 1-14 October 2015 ({route['early_flights']:,} flights) and compared on 15-28 October ({route['late_flights']:,} flights). October had been examined before, so this is development data. Times are medians of ten paired runs on 100,000 flights.\n",
            "| Rule | Budget | Late October AP | Loss | Apr-Jun 2016: routed | AP | F1 | Seconds | Speed vs full Fusion (95% interval) |\n|---|---|---|---|---|---|---|---|---|"]
    fast = speed["sizes"]["100000"]
    for rule, r in route["rules"].items():
        for b, v in r.items():
            if rule == "bands" and b in ("0", "100"):
                continue
            t, m = fast[f"{rule}_{b}"], v["april_june_2016"]
            name = {"0": "None (XGBoost + sequences)", "100": "All (full Fusion)"}.get(b, "Distance" if rule == "distance" else "Score bands")
            out.append(f"| {name} | {b}% | {pct(v['october']['ap'])} | {100 * route['loss_on_late_october'][rule][b]:.2f} | {pct(m['share_routed'])} | {pct(m['ap'])} | {pct(m['f1'])} | {t['median']:.1f} | {t['speedup_vs_full']:.1f}x ({t['speedup_ci95'][0]:.1f} to {t['speedup_ci95'][1]:.1f}) |")
    out += [f"\n- **The score-band rule at the 50% budget is the only faster version that passes the limit** of 0.10 AP points on late October.\n- The score-band rule beats the distance rule in AP at every budget, on late October and on April-June 2016.\n"
            "- Random routing (ten seeds) on April-June gives " + ", ".join(f"{pct(v['april_june_2016']['ap_mean'])} at {b}%" for b, v in route["random"].items()) + ". Both rules do better.\n"
            "- On April-June, F1 changes by only about 0.1 points across all versions.\n"
            "- F1 here differs slightly from other tables because these thresholds come from half of October.\n",
            f"### Speed at three sizes\n\n{speed['machine']['cpu']}, {speed['machine']['cores']} cores, no GPU, {speed['machine']['ram_gb']} GB RAM, {speed['machine']['threads']} threads, Transformer batches of {speed['machine']['transformer_batch']:,}. "
            f"Python {speed['machine']['python']}, PyTorch {speed['machine']['torch']}, XGBoost {speed['machine']['xgboost']}. Peak memory about {max(v['peak_mib'] for v in fast.values()):,.0f} MiB for every version. Times cover reading prepared inputs, both models, routing and merging, not building the features from raw data.\n",
            "| Version | 10,000 flights | 50,000 flights | 100,000 flights (middle half) | Flights per second |\n|---|---|---|---|---|"]
    for k, n in (("distance_0", "XGBoost + sequences"), ("bands_10", "Selective, bands, 10%"), ("bands_50", "Selective, bands, 50%"), ("distance_100", "Full Fusion")):
        a, b, c = (speed["sizes"][size][k] for size in ("10000", "50000", "100000"))
        out.append(f"| {n} | {a['median']:.2f} s | {b['median']:.2f} s | {c['median']:.2f} s ({c['middle_half'][0]:.2f} to {c['middle_half'][1]:.2f}) | {c['flights_per_second']:,.0f} |")
    return first, "\n".join(out) + "\n"


def later(pct):
    """April-June 2016, scored once under its own plan."""
    path = G / "april_june_2016.json"
    if not path.exists():
        return ""
    d = load(path)
    names = dict(logistic_regression="Logistic Regression*", random_forest="Random Forest*", xgboost="XGBoost", lightgbm="LightGBM", hybrid_ga="FlightFormer-GA", xgboost_sequence="XGBoost + sequences", lightgbm_sequence="LightGBM + sequences", transformer="FT-Transformer",
                 fusion_no_temporal="Fusion without temporal attention", fusion="**FlightFormer-Fusion**", adaptive_fusion="Adaptive fusion", feature_fusion="Feature-level fusion", seven_models="Seven models averaged", xgboost_no_aircraft="XGBoost, no aircraft inputs", fusion_no_aircraft="Fusion, no aircraft inputs")
    show = lambda p: "<0.001" if p <= .001 else f"{p:.3f}"
    out = [f"## Second unseen test: April-June 2016\n\n{d['rows']:,} flights, {pct(d['delayed'])} delayed. Scored once under `VALIDATION_PLAN_APR_JUN_2016.md`, which was committed before these outcomes were opened. "
           "Models and thresholds were frozen on 2015 data. A first run stopped for lack of memory after printing only Random Forest's AP; it was repeated with the simple baselines moved to a separate run and nothing else changed.\n", "| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | AP without hidden-aircraft flights |\n|---|---|---|---|---|---|---|---|"]
    out += [f"| {n} | {pct(m['ap'])} | {pct(m['roc_auc'])} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {pct(m['accuracy'])} | {pct(m['without_suspects']['ap'])} |" for k, n in names.items() if (m := d["models"].get(k))]
    out += [f"\n*Trained on a random 500,000 flights. Always predicting \"on time\" gives {pct(1 - d['delayed'])} accuracy.\n", "| Planned comparison | AP difference (95% interval) | Holm p | F1 difference | Holm p | AP gain of 0.5 or more? |\n|---|---|---|---|---|---|"]
    for a, f in zip(d["significance"]["ap"], d["significance"]["f1"]):
        x, y = (names[v].strip("*") for v in a["comparison"].split(" - "))
        out.append(f"| {x} vs {y} | {100 * a['difference']:+.2f} ({100 * a['ci95'][0]:+.2f} to {100 * a['ci95'][1]:+.2f}) | {show(a['p_holm'])} | {100 * f['difference']:+.2f} | {show(f['p_holm'])} | {'Yes' if a['difference'] >= d['smallest_useful_gain'] else 'No'} |")
    m, base = d["models"]["fusion"], d["models"]["xgboost"]
    out.append(f"\n- **FlightFormer-Fusion beats XGBoost and LightGBM by about one AP point**, as it did in January-March 2016.\n- **Its lead over its own parts and FlightFormer-GA is real but below the 0.5 points set beforehand as useful.** "
               "Combining the two models helps a little; the larger step comes from giving models the flight sequences.\n- **No alternative hybrid passed the decision rule**, so the simple average stays.\n"
               f"- Temporal attention itself adds very little here: {100 * (m['ap'] - d['models']['fusion_no_temporal']['ap']):+.2f} AP and {100 * (m['f1'] - d['models']['fusion_no_temporal']['f1']):+.2f} F1, because XGBoost already has the same sequences.\n"
               "- Scores are higher than in January-March because these are different flights, with slightly more delays. The models are the same.\n"
               f"- At its fixed threshold Fusion caught {m['TP']:,} of {m['TP'] + m['FN']:,} delays with {m['FP']:,} false alarms. XGBoost caught {base['TP']:,} with {base['FP']:,}.\n")
    return "\n".join(out) + "\n"


def main():
    nd = load(F / "november_december.json")["november_december"]
    sus, search = load("results/two_hour_clean/suspects.json"), load("results/two_hour/flightformer2_search.json")
    size, sens, shap = load(F / "size_sensitivity.json"), load(F / "ga_sensitivity.json"), load(F / "shap.json")
    scale = [json.loads(line) for line in (OLD / "scaling.jsonl").read_text().splitlines()]
    done = (F / "unseen.json").exists()
    rand = load(F / "random_controls.json")["test_ap"]
    c, m = nd["complement"], nd["models"]
    out = [f"""# FlightFormer-Fusion: results of the earlier version

**The final model is in `RICHER_INPUTS_RESULTS.md`.** It is the same hybrid with weather and richer inputs. This page keeps the earlier version, the leak that was fixed, and all tests done on the way.

**These replace `FINAL_RESULTS.md` and `TWO_HOUR_RESULTS.md`, whose scores were inflated by a leak.**

**Proposed hybrid:** FlightFormer-Fusion averages, in log-odds, a temporal FT-Transformer and an XGBoost that receives the same flight sequences as plain columns.
FlightFormer-GA, the original design, is kept as a comparison.

Main experiment: predicting delays two hours before departure. It became the main experiment on 26 December 2026, after the day-ahead study and earlier
two-hour rounds had been run. The day-ahead study is kept unchanged as the original experiment, and its scores are not comparable with these.

## The leak and the fix

The data records the aircraft that flew, not the one planned. In {sus['share_test']:.1%} of November-December flights that aircraft could not have been the planned one:
its previous flight was scheduled to end less than 25 minutes before this departure, or after it. {sus['delay_rate_test']:.0%} of those flights were delayed, against
{sus['delay_rate_other']:.1%} of the rest, so a late swap gave the answer away. The corrected models never train on those flights, and their aircraft inputs are hidden when scoring.
Swaps that leave a plausible schedule cannot be detected, so some leakage may remain. The model without aircraft inputs is the lower bound.

## Results on November-December 2015 ({nd['rows']:,} flights)

{table(m)}

Classifiers use seed 42. Thresholds were fixed on October. This period was used in earlier rounds, so treat it as **exploratory**. Always predicting "on time" gives {1 - nd['delayed']:.1%} accuracy.

## Statistical tests

Flights on nearby days are dependent, so whole seven-day blocks were resampled 5,000 times. Adjusted p-values use Holm's method across all twelve comparisons.

{tests(nd['significance'])}

## Why combine the Transformer and XGBoost? (November-December counts)

- **Stacking (FlightFormer-GA) does not help.** It is level with XGBoost on AP and lower on F1.
- **Averaging the two does help.** The fusion model beats both of its parts on AP and F1.
- **The reason:** they make partly different mistakes. At their best-F1 thresholds both catch {c['caught_by_both']:,} delays, XGBoost alone catches {c['only_xgboost']:,} more and the Transformer alone {c['only_transformer']:,} more.

## Ablation (AP, November-December)

| Removed | From | To | Change in points |
|---|---|---|---|
| Temporal attention | FlightFormer-GA {m['hybrid_ga']['ap']:.2%} | {m['hybrid_ga_no_temporal']['ap']:.2%} | {100 * (m['hybrid_ga_no_temporal']['ap'] - m['hybrid_ga']['ap']):+.2f} |
| Transformer outputs | FlightFormer-GA {m['hybrid_ga']['ap']:.2%} | {m['xgboost_ga']['ap']:.2%} (GA rerun) | {100 * (m['xgboost_ga']['ap'] - m['hybrid_ga']['ap']):+.2f} |
| GA | FlightFormer-GA {m['hybrid_ga']['ap']:.2%} | {m['hybrid']['ap']:.2%} | {100 * (m['hybrid']['ap'] - m['hybrid_ga']['ap']):+.2f} |
| Transformer | Fusion {m['fusion']['ap']:.2%} | {m['xgboost_sequence']['ap']:.2%} | {100 * (m['xgboost_sequence']['ap'] - m['fusion']['ap']):+.2f} |
| All aircraft inputs | XGBoost {m['xgboost']['ap']:.2%} | {m['xgboost_no_aircraft']['ap']:.2%} | {100 * (m['xgboost_no_aircraft']['ap'] - m['xgboost']['ap']):+.2f} |

Removing the GA *improves* AP slightly. Its benefit is size: 46 inputs instead of 106 and roughly half the training time.
Five random selections of the same size averaged {sum(rand) / 5:.2%} AP, and {sum(r > m['hybrid_ga']['ap'] for r in rand)} of the 5 beat the GA, so there is no evidence that the GA selects better inputs.
Giving XGBoost the same earlier-flight information as plain columns works better than stacking, so much of temporal attention's value is the information it sees.

## Confusion matrix for the fusion model

{points(m['fusion'])}

## What drives the predictions (SHAP, 8,000 October flights)

| Rank | XGBoost + sequences (half of the fusion model) | FlightFormer-GA |
|---|---|---|"""]
    for i in range(10):
        cell = lambda r: f"{r['feature']} ({r['mean_abs']:.3f}{'' if r['direction'] is None or abs(r['direction']) < .3 else ', higher = more delay' if r['direction'] > 0 else ', higher = less delay'})"
        out[0] += f"\n| {i + 1} | {cell(shap['xgboost_sequence'][i])} | {cell(shap['hybrid_ga'][i])} |"
    out[0] += "\n\nThe delay carried over from the aircraft's earlier flights matters most. SHAP describes the model, not causes.\n\n## Sensitivity\n\n**Training size** (October AP, corrected data)\n\n| Training flights | XGBoost | Transformer + XGBoost | FlightFormer-GA |\n|---|---|---|---|\n"
    for rows in sorted({r["rows"] for r in size}):
        r = {x["model"]: x["october_ap"] for x in size if x["rows"] == rows}
        out[0] += f"| {rows:,} | {r['xgboost']:.2%} | {r['hybrid']:.2%} | {r['hybrid_ga']:.2%} |\n"
    out[0] += "\nThe Transformer behind the hybrids was always trained on the full data, so their small-sample scores are flattering.\n\n**GA settings** (one change at a time from population 12, 8 generations; 600,000 training flights, corrected data)\n\n| Change | Inputs kept | October AP |\n|---|---|---|\n"
    out[0] += "\n".join(f"| {r['change']} | {r['columns']} | {r['october_ap']:.2%} |" for r in sens)
    out[0] += "\n\n**Transformer settings** (July AP on a 500,000-flight sample, run *before* the leak was fixed, so use them only to compare settings)\n\n| Dimension | Layers | Heads | Dropout | Learning rate | FT tokens | Temporal | July AP |\n|---|---|---|---|---|---|---|---|\n"
    out[0] += "\n".join(f"| {x['dim']} | {x['layers']} | {x['heads']} | {x['dropout']} | {x['lr']} | {'yes' if x['ft'] else 'no'} | {'yes' if x.get('temporal') else 'no'} | {x['july_ap']:.2%} |" for x in search["trials"])
    out[0] += "\n\nThe temporal row overstates its value, because that input carried most of the leak.\n\n## Scalability (2 CPU cores, one process per measurement)\n\n| Training flights | Model | Training time | Scoring 200,000 flights | Peak memory |\n|---|---|---|---|---|\n"
    out[0] += "\n".join(f"| {r['rows']:,} | {SHORT[r['model']]} | {r['train_seconds']:,.0f} s{' (est.)' if r['estimated'] else ''} | {r['inference_seconds_200k']:.1f} s | {r['peak_mb']:,.0f} MiB |" for r in scale)
    out[0] += "\n\nMeasured before the leak fix, with the same number of inputs and settings. Transformer times are extrapolated from 200 steps. Hybrid times exclude the Transformer they depend on.\n"
    if done:
        u = load(F / "unseen.json")["unseen_2016"]
        v, months, cap = u["models"], u["months"], u["significance"]["ap_intervals"]["fusion"]
        order = ("xgboost", "xgboost_sequence", "transformer", "hybrid_ga", "fusion")
        block = f"""## Main result: unseen data, January-March 2016 ({u['rows']:,} flights)

No model, feature or threshold used 2016 data. The plan was written first (`VALIDATION_PLAN_2016.md`, amended three times, each time before the
data was opened), and every model was scored once. {u['delayed']:.1%} of these flights were delayed, so always predicting "on time" gives {1 - u['delayed']:.1%} accuracy.

{table(v)}

- **Fusion is the best model**, with {v['fusion']['ap']:.2%} AP (95% interval {cap[0]:.1%} to {cap[1]:.1%}). It beats both of its parts on AP and F1.
- **Planned primary comparison:** FlightFormer-GA is ahead of XGBoost by {100 * (v['hybrid_ga']['ap'] - v['xgboost']['ap']):.2f} AP points. This is statistically clear but very small, and its F1 is {100 * (v['xgboost']['points']['best_f1']['f1'] - v['hybrid_ga']['points']['best_f1']['f1']):.1f} points lower.
- **The order of the main models matches November-December 2015.** Scores are lower partly because fewer 2016 flights were delayed.

{tests(u['significance'])}

Confusion matrix for the fusion model (thresholds fixed on October 2015):

{points(v['fusion'])}

AP by month:

| Month | {' | '.join(SHORT[k] for k in order)} |
|---|{'---|' * len(order)}
""" + "\n".join(f"| {n} 2016 | " + " | ".join(f"{months[i][k]:.2%}" for k in order) + " |" for i, n in (("1", "January"), ("2", "February"), ("3", "March"))) + "\n"
        out[0] = out[0].replace("## Results on November-December 2015", block + "\n## Results on November-December 2015")
    else:
        out.append("## Unseen data: January-March 2016\n\n**Not scored yet.** The plan is in `VALIDATION_PLAN_2016.md`.\n")
    pct = lambda v: f"{100 * v:.2f}%"
    out[0] = out[0].replace("## Main result: unseen data", later(pct) + "\n## First unseen test") if later(pct) else out[0]
    out.append(study())
    out.append(second_round(pct))
    newest, more = evidence(pct)
    out.append(more)
    out.append(selective(pct))
    if newest:
        out[0] = out[0].replace("## Second unseen test", newest + "## Second unseen test", 1)
    out.append("""## Limitations

- Swaps with a plausible schedule cannot be found in this data, and publication times are unknown.
- Weather is not included.
- The planned 2016 test used one Transformer seed. Three seeds are compared above.
- XGBoost and LightGBM were not tuned again after the leak was fixed.
- XGBoost and LightGBM use sensible fixed settings. Optuna did not improve XGBoost on October in the earlier round.
""")
    Path("CORRECTED_RESULTS.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
