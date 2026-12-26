"""Write CORRECTED_RESULTS.md from the saved JSON files."""
import json
from pathlib import Path

F, OLD = Path("results/two_hour_clean/final"), Path("results/two_hour/final")
load = lambda p: json.loads(Path(p).read_text())
NAMES = dict(xgboost="XGBoost", lightgbm="LightGBM", xgboost_ga="XGBoost + GA", xgboost_sequence="XGBoost + sequence columns", transformer="FT-Transformer (temporal attention)",
             hybrid="Transformer + XGBoost (stacked)", hybrid_ga="FlightFormer-GA (stacked + GA)", hybrid_ga_no_temporal="FlightFormer-GA without temporal attention", combined="FlightFormer-GA + Transformer",
             fusion="**Fusion: XGBoost + sequences, averaged with Transformer**", xgboost_no_aircraft="XGBoost without aircraft inputs")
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


def main():
    nd = load(F / "november_december.json")["november_december"]
    sus, search = load("results/two_hour_clean/suspects.json"), load("results/two_hour/flightformer2_search.json")
    size, sens, shap = load(F / "size_sensitivity.json"), load(F / "ga_sensitivity.json"), load(F / "shap.json")
    scale = [json.loads(line) for line in (OLD / "scaling.jsonl").read_text().splitlines()]
    done = (F / "unseen.json").exists()
    rand = load(F / "random_controls.json")["test_ap"]
    c, m = nd["complement"], nd["models"]
    out = [f"""# Corrected two-hour results

**These replace `FINAL_RESULTS.md` and `TWO_HOUR_RESULTS.md`, whose scores were inflated by a leak.**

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
    out.append("""## Limitations

- Swaps with a plausible schedule cannot be found in this data, and publication times are unknown.
- Weather is not included.
- The Transformer uses one seed. Three seeds of each main XGBoost model gave AP within 0.2 points.
- XGBoost and LightGBM use sensible fixed settings. Optuna did not improve XGBoost on October in the earlier round.
""")
    Path("CORRECTED_RESULTS.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
