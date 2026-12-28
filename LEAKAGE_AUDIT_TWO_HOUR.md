# Leakage audit: two-hour experiment

**Task:** will a flight leave 15 or more minutes late, predicted exactly two hours before its scheduled departure? The cutoff is computed per flight in a common
clock (every airport's time zone is worked out from the timetable). Cancelled flights have no departure delay and are excluded. Diverted flights are kept.

**Main weakness:** the data holds the aircraft that flew, not the aircraft planned at the cutoff. This cannot be fully fixed with BTS data. See "Aircraft" below.

## Every input

| Inputs | Source | Newest event used | Known at the cutoff? | Check |
|---|---|---|---|---|
| Airline, airports, route, flight number, scheduled times, duration, distance | Timetable | Before the day | Yes, assuming the recorded timetable is the one published in advance | Code review |
| Weekday, hour, season, holiday, weekend | Calendar | None | Yes | Code review |
| Departures and arrivals per airport hour and day, peak flag | Timetable, including flights later cancelled | Before the day | Yes, same assumption | Code review |
| Delay rates and mean delays (airline, airports, route, flight, hour) over 3, 7, 28, 30 days and all time | Past outcomes | At least two days before the flight | Yes | Unit tests; December rebuilt from raw data, at least 99.97% equal per column |
| Airport, airline and whole-network delays in recent minutes and hours | Actual departures and arrivals | The cutoff | Yes, if airlines report departures at once. The data has no publication time | Future records changed, inputs stayed the same (`tests/test_live_features.py`) |
| Overdue flights (scheduled to have left, not yet left) | Timetable and actual departures | The cutoff | Yes | Same test |
| Taxi-out time at the airport | Flights already in the air | The cutoff | Yes | Same test |
| Airport's last four hours (sequence) | Actual departures | The cutoff | Yes | Same test |
| Aircraft's previous flights, ground time, carried delay (columns and four-flight sequence) | Recorded tail number, timetable, actual times | The cutoff | **Partly.** The times are known, but the aircraft assignment may not be | Same test for the times; next section for the aircraft |
| Fill values, category codes, input scaling | Training period | September 2015 | Yes | Code review |

## If an input arrived too late

| Input | Event time | When it became available | Too late: action | Unknown: action |
|---|---|---|---|---|
| Incoming flight's departure or landing | Recorded | **Not in the data** | Treated as "not yet known" when the event is after the cutoff | Marked missing |
| Airport and airline delay statistics | Recorded | **Not in the data** | Only events up to the cutoff are counted | Left out |
| Delay history | Recorded | Assumed two days later | Left out | Left out |
| Aircraft identity | Recorded aircraft only | **Not in the data** | Hidden when it could not have been planned | Scores without aircraft inputs are reported |
| This flight's delay | Recorded | After the event | Label only | Flight excluded |

A landing at 11:55 reported at 12:05 would count as known at 12:00 here. The data has no report times, so this cannot be checked. Assignment logs are not public, so late swaps with a
plausible schedule cannot be ruled out. Routing uses only the XGBoost score, so it adds no new information.

## Aircraft

The recorded aircraft can differ from the planned one after a late swap. When the previous flight of the recorded aircraft was scheduled to end less than 25 minutes before
departure, that aircraft cannot have been the plan, so the swap itself reveals trouble. For those flights every aircraft input is hidden, and they are left out of training
(`src/clean_aircraft.py`). Three things follow:

1. **Hidden inputs could themselves be a clue.** The models never trained on a hidden flight, so they could not learn that link. Scores without these flights are also reported.
2. **Plausible swaps cannot be detected.** Some may remain.
3. **Lower bound:** the same models with no aircraft input at all. FlightFormer-Fusion then scores 41.45% AP instead of 63.12% on January-March 2016. The real value of a
   deployed system lies between the two and depends on how often the aircraft is known two hours ahead.

## Flights used

| Period | Role | Scheduled | Cancelled | Used | Delayed | Aircraft inputs hidden | Delayed among hidden |
|---|---|---|---|---|---|---|---|
| Jan-Sep 2015 | Training | 4,385,712 | 74,768 | 4,310,944 | 19.2% | 133,616 (not used in training) | 66.3% |
| Oct 2015 | Decisions | 486,165 | 2,454 | 483,711 | 12.5% | 8,744 | 69.6% |
| Nov-Dec 2015 | Test, looked at repeatedly | 947,202 | 12,662 | 934,540 | 17.9% | 23,453 | 69.2% |
| Jan-Mar 2016 | Unseen test, scored once | 1,348,838 | 23,221 | 1,325,617 | 16.1% | 34,424 | 63.7% |
| Apr-Jun 2016 | Second unseen test, scored once | 1,428,625 | 11,600 | 1,417,025 | 16.9% | 32,605 | 73.6% |
| Jul-Sep 2016 | Third unseen test, scored once | 1,455,682 | 17,719 | 1,437,963 | 19.2% | 38,767 | 75.0% |

Training stops on 27 September and decisions use 1-28 October (440,062 flights), so there is a gap of a few days before each later period. After the gap and the
hidden flights are removed, 4,129,737 flights are used for training.

## Mistakes found and corrected

- **Late swaps** (above) inflated the first two-hour scores (69% AP). Those scores are superseded.
- **Column order:** the first adaptive-fusion test gave 2016 inputs to its gate in a different order from training. Its 2016 score (62.67% AP) was wrong; corrected, it is
  63.11%, level with FlightFormer-Fusion. No other model was affected, and a test now covers it.

- **Wrong airport** (found 27 December): some recorded aircraft had a previous flight scheduled to end at another airport, or overlapping this one, so they were swapped in later. About 0.8% of 2016 flights, up to 43% of them late. The time test missed them.
  They raised the published Fusion AP by 0.12 to 0.16 points. `src/broken_links.py` hides their aircraft inputs; the version with richer inputs is trained and tested that way.
- **Departure hour groups:** the morning and evening tables compared a category number with clock hours and were one hour off. They now use the timetable. No score or ranking of models changed.

## Weather (final model)

| Input | Known at the cutoff because | Not checked |
|---|---|---|
| Observations | Report time at least 10 minutes before the cutoff | When the report was really received |
| Forecasts | Issue time at least 5 minutes before the cutoff | Same |
| Usual turnaround, flight time, airport capacity | Earlier calendar months only | - |

Late reports were tested too: with all live information 15 or 30 minutes older, Fusion's AP falls from 65.4% to 63.7% and 61.5% (`src/late_reports.py`).

Tests change every event after the cutoff and confirm that no new input moves (`tests/test_extra_features.py`, `tests/test_weather.py`).

## Not solved

- No planned aircraft assignments and no publication times are in the data.
- Weather covers the 43 busiest airports.
