"""Writes RICHER_INPUTS_RESULTS.md from the saved results. python -m src.richer_report"""
import json
from pathlib import Path

F, E = Path("results/two_hour_linked/richer"), Path("results/two_hour_linked")
load = lambda p: json.loads(Path(p).read_text())
pct = lambda v: f"{100 * v:.2f}%"
show = lambda p: "<0.001" if p < .001 else f"{p:.3f}"
NAMES = dict(plain_xgboost="XGBoost (no sequences)", current_xgboost="XGBoost + sequences", current_transformer="FT-Transformer", current_fusion="Current Fusion", new_xgboost="New XGBoost", new_transformer="New FT-Transformer", new_fusion="**New Fusion**")


def optional(name):
    return load(F / f"{name}.json") if (F / f"{name}.json").exists() else None


def ablation():
    r = optional("ablation")
    if not r:
        return []
    full, best = r["versions"]["all new inputs"], {t["comparison"].split(" - ")[1]: t for t in r["tests"]["last"]["ap"]}
    early, f1 = {t["comparison"].split(" - ")[1]: t for t in r["tests"]["october"]["ap"]}, {t["comparison"].split(" - ")[1]: t for t in r["tests"]["last"]["f1"]}
    out = [f"## Which inputs matter for the hybrid\n\nBoth models were trained again without one group of inputs at a time, on the same {r['training_flights']:,} flights with the same settings. Smaller training data gives lower scores than the final model, so only the differences count. Exploratory: these flights had been used before.\n",
           "| Version | Inputs | Fusion AP, Oct-Dec 2016 | AP lost (95% interval) | Holm p | F1 lost | AP lost, October 2015 |\n|---|---|---|---|---|---|---|", f"| All inputs | {full['columns']} | {pct(full['last']['fusion'])} | - | - | - | - |"]
    for k, t in sorted(best.items(), key=lambda i: -i[1]["difference"]):
        v = r["versions"][k]
        out.append(f"| {k.capitalize()} | {v['columns']} | {pct(v['last']['fusion'])} | {100 * t['difference']:.2f} ({100 * t['ci95'][0]:.2f} to {100 * t['ci95'][1]:.2f}) | {show(t['p_holm'])} | {100 * f1[k]['difference']:.2f} | {100 * early[k]['difference']:.2f} |")
    whole, sky = best["current inputs only"]["difference"], best["without weather and forecasts"]["difference"]
    out.append(f"\n**Weather and forecasts bring almost the whole gain:** without them the hybrid loses {100 * sky:.2f} points, and without any new input {100 * whole:.2f}. Delay history helps a little. Aircraft timing and airport load make no clear difference to AP.")
    out.append("\nThe intervals cover differences between days, not differences between training runs, so gaps of about 0.1 points or less should not be read as real. Groups overlap: what one group loses, another can partly replace.\n")
    return out


def policy():
    r = optional("policy")
    if not r:
        return []
    name, budget = r["chosen"]["rule"], str(r["chosen"]["budget"])
    kinds = dict(bands="Score bands", distance="Distance to the threshold", context="Context router", random="Random")
    out = ["## Selective Fusion with the final models\n", "XGBoost scores every flight, and the Transformer runs only on part of them. **This is an optional faster mode. The main result always uses the full Fusion.** Rules were fitted on 1-14 October 2015 and chosen on 15-28 October. The share is now exact: it is applied inside every 15 minutes of "
           "cutoff times, so it no longer drifts (the earlier version sent 67% at a 50% setting). The context router is a small tree model that also sees aircraft status, airport backlog and weather.\n",
           "| Rule | Sent to the Transformer | AP, late October 2015 | AP, Oct-Dec 2016 | F1, Oct-Dec 2016 |\n|---|---|---|---|---|"]
    for k in ("bands", "distance", "context", "random"):
        for b in ("10", "30", "50"):
            v, mark = r["selective"][k][b], "**" if (k, b) == (name, budget) else ""
            out.append(f"| {mark}{kinds[k]}{mark} | {b}% | {pct(v['late_october']['ap'])} | {pct(v['2016_4']['ap'])} | {pct(v['2016_4']['f1'])} |")
    v, w = r["selective"]["bands"]["100"], r["selective"]["bands"]["0"]
    out += [f"| Full Fusion | 100% | {pct(v['late_october']['ap'])} | {pct(v['2016_4']['ap'])} | {pct(v['2016_4']['f1'])} |", f"| New XGBoost only | 0% | {pct(w['late_october']['ap'])} | {pct(w['2016_4']['ap'])} | {pct(w['2016_4']['f1'])} |",
            f"\nChosen: {kinds[name].lower()} at {budget}%, the smallest share that lost at most 0.10 AP and 0.20 F1 points on late October. The context router is better at 10-20% but not at 50%. F1 here uses thresholds from 1-14 October, so it differs slightly from the main table.\n",
            "## Probabilities and alert settings\n", "**Calibration.** A sigmoid correction fitted on 1-14 October 2015 makes the probabilities more accurate in every later period and does not change AP. An isotonic correction is slightly more accurate but creates ties, which costs about 0.8 AP points, so sigmoid is the one to use. Expected calibration error on October-December 2016: "
            + ", ".join(f"{k if k != 'none' else 'no correction'} {pct(q['2016_4']['ece'])}" for k, q in r["calibration"].items()) + f". Brier score: {r['calibration']['none']['2016_4']['brier']:.4f}, {r['calibration']['sigmoid']['2016_4']['brier']:.4f} and {r['calibration']['isotonic']['2016_4']['brier']:.4f}.\n",
            "**Fusion weight.** Giving the Transformer 30% to 70% of the weight changes AP by at most " + f"{max(100 * (max(q[k] for q in r['weights'].values()) - r['weights']['0.5'][k]) for k in r['weights']['0.5']):.2f} points above the equal weights, so 50-50 stays.\n",
            "**One model, different alert settings** (each score level fixed on October 2015, tested on October-December 2016)\n", "| Goal | Alert when probability is at least | Precision | Recall | F1 | Accuracy |\n|---|---|---|---|---|---|"]
    for k, q in r["policies"].items():
        if "costs" not in k:
            out.append(f"| {k} | {pct(q['score'])} | " + " | ".join(pct(q["2016_4"][m]) for m in ("precision", "recall", "f1", "accuracy")) + " |")
    out.append("\nHigher accuracy is possible only by missing more delays. The best-F1 setting also happens to be the cheapest one if a missed delay costs three times a false alarm.\n")
    return out


def benchmark():
    r = optional("benchmark")
    if not r:
        return []
    p, sizes = r["predict"], sorted((v for k, v in r.items() if k.startswith("size_")), key=lambda v: v["flights"])
    out = ["## Speed, memory and scaling\n", "Two CPU cores, 8 GB of memory, no GPU. Inputs are already prepared; reading them is included. Times are medians.\n", "| Flights | Mode | Seconds | Flights per second | Peak memory |\n|---|---|---|---|---|"]
    for n in ("10000", "100000", "1000000"):
        for b, k in (("0", "New XGBoost only"), ("50", "Selective Fusion, 50%"), ("100", "Full Fusion")):
            out.append(f"| {int(n):,} | {k} | {p[n][b]['median']:.2f} | {p[n][b]['flights_per_second']:,.0f} | {p[n][b]['peak_mib']:,.0f} MiB |")
    m = p["1000000"]
    out.append(f"\nOn a million flights Selective Fusion is {m['100']['median'] / m['50']['median']:.1f} times faster than full Fusion. A live batch of 200 flights takes {p['batch_of_200']['p50_ms']:.0f} ms (95% within {p['batch_of_200']['p95_ms']:.0f} ms). The two model files take {p['model_mb']:.1f} MB.\n")
    if sizes:
        out.append("**Training on more flights**\n\n| Training flights | Transformer | XGBoost | Peak memory* | XGBoost AP | Transformer AP | Fusion AP (October 2015) |\n|---|---|---|---|---|---|---|")
        out += [f"| {v['flights']:,} | {v['transformer_seconds'] / 60:.1f} min | {v['xgboost_seconds'] / 60:.1f} min | {v['peak_mib']:,.0f} MiB | {pct(v['xgboost_ap'])} | {pct(v['transformer_ap'])} | {pct(v['fusion_ap'])} |" for v in sizes]
        out.append("\n*Whole process, including the parts of the input files that the system keeps in memory.\n")
    return out


def more():
    r, late, out = optional("more"), optional("late_reports"), []
    if r:
        names = dict(zip(("2016_1", "2016_2", "2016_3", "2016_4"), ("Jan-Mar", "Apr-Jun", "Jul-Sep", "Oct-Dec")))
        out += ["## Is the result luck? Three training runs\n", "| Period (2016) | Fusion AP, seeds 42 / 43 / 44 | Mean | Spread (SD) | All three averaged | F1, seeds 42 / 43 / 44 |\n|---|---|---|---|---|---|"]
        for k, n in names.items():
            m = r["periods"][k]["models"]
            v, f = ([m[f"fusion_{q}"][c] for q in (42, 43, 44)] for c in ("ap", "f1"))
            mean = sum(v) / 3
            out.append(f"| {n} | " + " / ".join(pct(q) for q in v) + f" | {pct(mean)} | {100 * (sum((q - mean) ** 2 for q in v) / 2) ** .5:.2f} | {pct(m['fusion_three_seeds']['ap'])} | " + " / ".join(pct(q) for q in f) + " |")
        out += ["\nThe final model stays the single one with seed 42, which was tested first. Averaging three runs costs three times as much.\n", "## Without any aircraft information\n",
                "A second pair of models that never sees which aircraft flies. It is for flights without aircraft data, and it is the honest lower limit, because aircraft assignments are the main leakage risk.\n",
                "| Period (2016) | XGBoost, earlier inputs | New XGBoost | New Fusion | Main model with aircraft inputs empty | New Fusion F1 |\n|---|---|---|---|---|---|"]
        for k, n in names.items():
            m = r["periods"][k]["models"]
            out.append(f"| {n} | " + " | ".join(pct(m[c]["ap"]) for c in ("no_aircraft_current_xgboost", "no_aircraft_new_xgboost", "no_aircraft_new_fusion", "main_fusion_aircraft_hidden")) + f" | {pct(m['no_aircraft_new_fusion']['f1'])} |")
        out.append("\nThe new inputs add about 2 points here. Here Fusion ranks flights better than XGBoost alone, but its F1 is slightly lower (by 0.2 to 0.4 points), so for yes-or-no alerts without aircraft data XGBoost is enough.\n")
    if late:
        now = load(F / "october_december_2016.json")["periods"]["2016_4"]["models"]
        out += ["## If all reports arrived late\n", "The main result assumes that departures, landings and weather reports are known as soon as they are due. Here every live input was rebuilt as if nothing from the last 15 or 30 minutes before the cutoff had arrived yet. The final models were not trained again, so this is a hard test.\n",
                "| Reports arrive | New XGBoost AP | New Fusion AP | Fusion F1 |\n|---|---|---|---|", f"| At once (main result) | {pct(now['new_xgboost']['ap'])} | {pct(now['new_fusion']['ap'])} | {pct(now['new_fusion']['f1'])} |"]
        out += [f"| {k} minutes late | {pct(v['new_xgboost']['ap'])} | {pct(v['new_fusion']['ap'])} | {pct(v['new_fusion']['f1'])} |" for k, v in late.items()]
        low = late["30"]
        out += [f"\n**This matters in real use.** Fifteen minutes cost {100 * (now['new_fusion']['ap'] - late['15']['new_fusion']['ap']):.1f} AP points and thirty minutes {100 * (now['new_fusion']['ap'] - low['new_fusion']['ap']):.1f}. "
                + ("At thirty minutes Fusion no longer beats XGBoost. " if low["new_fusion"]["ap"] <= low["new_xgboost"]["ap"] else "") + "The scores in this report hold only when live data arrives quickly.\n"]
    return out


def main():
    last, early, screen, weather, tune, search, links, effect, old, shap = (load(p) for p in (F / "october_december_2016.json", F / "january_september_2016.json", F / "screen.json", F / "weather.json", F / "tune.json", F / "transformer_search.json",
                                                                                       E / "links.json", E / "effect.json", F / "published_models_october_december_2016.json", F / "importance.json"))
    d = last["periods"]["2016_4"]
    ap = {r["comparison"]: r for r in d["significance"]["ap"]}
    f1 = {r["comparison"]: r for r in d["significance"]["f1"]}
    main_ap, main_f1 = ap["new_fusion - current_fusion"], f1["new_fusion - current_fusion"]
    out = [f"""# FlightFormer-Fusion: final results

This is the final hybrid model: FlightFormer-Fusion with weather and richer inputs.

**Result:** on October-December 2016, which no model had seen, the new Fusion reaches **{pct(d['models']['new_fusion']['ap'])} AP and {pct(d['models']['new_fusion']['f1'])} F1**. The current Fusion, retrained the same way, reaches
{pct(d['models']['current_fusion']['ap'])} and {pct(d['models']['current_fusion']['f1'])}. The gain is {100 * main_ap['difference']:+.2f} AP points (95% interval {100 * main_ap['ci95'][0]:+.2f} to {100 * main_ap['ci95'][1]:+.2f}) and {100 * main_f1['difference']:+.2f} F1 points.
The plan required at least +0.50 AP, so the new version **{'is accepted' if last['accepted'] else 'is not accepted'}**.

The architecture is the same: a 50-50 average of a temporal FT-Transformer and XGBoost. The gain comes from new information, almost all of it from weather and forecasts (see the ablation below).

## Final test: October-December 2016

{d['rows']:,} flights, {pct(d['delayed'])} delayed. Scored once under `VALIDATION_PLAN_OCT_DEC_2016.md`, committed before the files were opened. Models and thresholds were fixed on 2015 data.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Log loss | Brier |
|---|---|---|---|---|---|---|---|---|"""]
    for k, n in NAMES.items():
        m = d["models"][k]
        out.append(f"| {n} | " + " | ".join(pct(m[c]) for c in ("ap", "roc_auc", "precision", "recall", "f1", "accuracy")) + f" | {m['log_loss']:.4f} | {m['brier']:.4f} |")
    simple = load(F / "simple_baselines.json")["models"]
    for k, n in (("random_forest", "Random Forest*"), ("logistic_regression", "Logistic Regression*")):
        m = simple[k]
        out.append(f"| {n} | " + " | ".join(pct(m[c]) for c in ("ap", "roc_auc", "precision", "recall", "f1", "accuracy")) + f" | {m['log_loss']:.4f} | {m['brier']:.4f} |")
    o = old["fusion"]
    out.append(f"| Published Fusion, unchanged | {pct(o['ap'])} | - | {pct(o['precision'])} | {pct(o['recall'])} | {pct(o['f1'])} | {pct(o['accuracy'])} | - | - |")
    o = old["plain_xgboost"]
    out.append(f"| Published XGBoost, unchanged | {pct(o['ap'])} | - | {pct(o['precision'])} | {pct(o['recall'])} | {pct(o['f1'])} | {pct(o['accuracy'])} | - | - |")
    out.append("\n*Added after the main test, with the same 102 inputs as XGBoost (Logistic Regression without route, airline-route and flight number, which have thousands of values each), settings from the earlier study, and thresholds from October 2015. Trained on a random 500,000 flights because of memory.")
    out.append(f"\nAlways predicting \"on time\" gives {pct(1 - d['delayed'])} accuracy. Accuracy does not improve: the new Fusion catches more delays ({d['models']['new_fusion']['TP']:,} against {d['models']['current_fusion']['TP']:,}) with about as many errors overall.\n\n"
               "| Comparison | AP difference (95% interval) | Holm p | F1 difference | Holm p |\n|---|---|---|---|---|")
    for key, r in ap.items():
        a, b = (NAMES[k].strip("*") for k in key.split(" - "))
        out.append(f"| {a} vs {b} | {100 * r['difference']:+.2f} ({100 * r['ci95'][0]:+.2f} to {100 * r['ci95'][1]:+.2f}) | {show(r['p_holm'])} | {100 * f1[key]['difference']:+.2f} | {show(f1[key]['p_holm'])} |")
    m, c = d["models"]["new_fusion"], d["models"]["current_fusion"]
    out.append(f"\n**Where the gain is:** with weather data at the departure airport ({pct(d['weather_share'])} of flights) AP goes from {pct(c['ap_weather'])} to {pct(m['ap_weather'])}; without it, from {pct(c['ap_no_weather'])} to {pct(m['ap_no_weather'])}. "
               f"Flights whose aircraft inputs are hidden go from {pct(c['ap_aircraft_hidden'])} to {pct(m['ap_aircraft_hidden'])}.\n")
    out.append("## The same models on January-September 2016 (exploratory)\n\nThese quarters had been used before, so they only show that the gain is steady.\n\n| Period | XGBoost AP | Current Fusion AP | New Fusion AP | Gain | Current F1 | New F1 |\n|---|---|---|---|---|---|---|")
    for name, q in zip(("Jan-Mar", "Apr-Jun", "Jul-Sep"), early["periods"].values()):
        m = q["models"]
        out.append(f"| {name} | {pct(m['plain_xgboost']['ap'])} | {pct(m['current_fusion']['ap'])} | {pct(m['new_fusion']['ap'])} | {100 * (m['new_fusion']['ap'] - m['current_fusion']['ap']):+.2f} | {pct(m['current_fusion']['f1'])} | {pct(m['new_fusion']['f1'])} |")
    out.append("""
## New inputs

| Group | What it says | Known at the cutoff because |
|---|---|---|
| Aircraft timing (10) | When the incoming aircraft should be ready: its position, usual flight time for the route, usual turnaround of the airline at this airport (instead of a fixed 35 minutes) | Events up to the cutoff; usual times from earlier months only |
| Airport load (19) | Flights due in the next hours against what the airport normally handles, backlog, trend, the airline's delays here today | Timetable, and events up to the cutoff |
| Delay history (20) | Late share over 28 and 120 days by airline, airport, hour and route, pulled to the average when there are few flights | Flights at least two days old |
| Weather observations (34) | Wind, gusts, visibility, clouds, temperature, rain, snow, fog, thunder at both airports | Report at least 10 minutes old at the cutoff |
| Weather forecasts (26) | Airport forecast for the departure and arrival time | Issued at least 5 minutes before the cutoff |

Weather covers the 43 busiest airports. Source: Iowa Environmental Mesonet, Iowa State University (METAR and TAF archives).

**What helped** (XGBoost, one million flights, 2015; weather from 19 airports at that time)

| Inputs | Columns | August AP | October AP |
|---|---|---|---|""")
    for r in screen + weather:
        out.append(f"| {r['label'].capitalize()} | {r['columns']} | {pct(r['august']['ap'])} | {pct(r['october']['ap'])} |")
    out.append("\n**XGBoost settings** (all new inputs): " + "; ".join(f"{r['label']} {pct(r['august']['ap'])} / {pct(r['october']['ap'])}" for r in tune) + ". \"Slower and longer\" (800 rounds, learning rate 0.03) was chosen. Depths 6 and 10 were tried earlier without weather and were not better on both months.\n")
    means = {}
    for r in search:
        means.setdefault(r["label"], []).append(r["july_ap"])
    out.append("**Transformer** (500,000 flights, July 2015, two seeds): " + "; ".join(f"{k} {pct(sum(v) / len(v))}" for k, v in means.items()) + ". Hiding aircraft inputs at random during training made it worse, so it was not used.\n")
    out.append("**Which inputs the new XGBoost relies on** (mean effect on the score, SHAP, October 2015): " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(shap["groups"].items(), key=lambda i: -i[1])) + f". The strongest single input is new, `{shap['top'][0][0]}`, but it mostly replaces what other aircraft inputs already said: the ablation below finds no measurable loss without the aircraft timing group.\n")
    out.append(f"""## A second leak, found and fixed

An aircraft's planned flights connect: each starts where the last one ended. When the recorded aircraft's previous flight was scheduled to end at **another airport**, or to overlap this one, the aircraft was swapped in later. The earlier filter
tested times but not airports. {pct(links['2015']['airport_test'])} of 2015 flights were affected and {pct(links['2015']['delayed_airport_test'])} of them were late, against {pct(links['2015']['delayed_other'])} of the others. Aircraft inputs are now hidden for them, and they are not used in training.

**Effect on the published scores (AP without these flights):**

| Period | Published Fusion | Without them | Published XGBoost | Without them |
|---|---|---|---|---|""")
    for k, r in effect.items():
        out.append(f"| {k} | {r['fusion']}% | {r['fusion_without']}% | {r['xgboost'] or '-'}{'%' if r['xgboost'] else ''} | {r['xgboost_without'] or '-'}{'%' if r['xgboost_without'] else ''} |")
    r = old["plain_xgboost"]
    out.append(f"\nThe conclusions do not change. The published plain XGBoost also learned from these flights that missing aircraft information means delay. Retrained, it scores {pct(r['retrained']['ap'])} instead of {pct(r['ap'])} on October-December 2016, but on flights with visible aircraft "
               f"information the two are level ({pct(r['retrained']['ap_visible_aircraft'])} and {pct(r['ap_visible_aircraft'])}).\n")
    out += ablation() + policy() + benchmark() + more()
    out.append("## Alerts in real time\n\nEach flight is decided at its own cutoff, without seeing later flights. The daily allowance is a share of the scheduled flights, and how it is spread over the day was fixed on October 2015 (`src/alerts.py`). \"Hindsight\" ranks the whole day at once and is only a reference.\n\n"
               "| Period | Allowance | Model | Alerts sent | Delays found | Precision | Recall | Unused | Hindsight: delays found |\n|---|---|---|---|---|---|---|---|---|")
    label = dict(xgboost="XGBoost + sequences", transformer="FT-Transformer", fusion="Published Fusion", plain_xgboost="XGBoost", current_fusion="Current Fusion", new_fusion="New Fusion")
    alerts = [("Oct-Dec 2016", load(E / "evidence" / "real_time_alerts_october_december.json"))] + [(n, load("results/two_hour_clean/evidence/real_time_alerts.json")[k]) for n, k in (("Apr-Jun 2016", "april_june_2016"), ("Jul-Sep 2016", "july_september_2016"))]
    for name, table in alerts:
        for share, rows in table.items():
            for k, v in rows.items():
                t = v["real_time"]
                out.append(f"| {name} | {int(share) / 10:.0f}% | {label[k]} | {t['checked']:,} | {t['delays_found']:,} | {pct(t['precision'])} | {pct(t['recall'])} | {t['unused']:,} | {v['hindsight']['delays_found']:,} |")
    out.append("""
- On October-December the new Fusion finds the most delays at every allowance.
- **On April-September the published Fusion finds slightly fewer delays than XGBoost + sequences in real time**, although it ranks better in hindsight. The score levels needed were set in October 2015, so a likely reason is that the
  scores drifted by summer; this was not tested. A real system would refresh those levels regularly.
- The policy is simple and was not tuned on 2016.

## Limits

- The data has no planned aircraft assignments. Swaps that look plausible cannot be detected, so aircraft inputs may still help a little too much.
- The data has no times at which events, weather reports or forecasts were received. The 10 and 5 minutes above, and immediate reporting of departures and landings, are assumptions. Late reports lower the scores clearly (see above).
- Weather covers 43 airports. Flights from other airports gained too, partly through weather at their destination.
- Usual turnaround and flight times are estimates from past flights, not airline standards.
- All four quarters of 2016 have now been used. Any further change needs new data for a clean test.
""")
    Path("RICHER_INPUTS_RESULTS.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
