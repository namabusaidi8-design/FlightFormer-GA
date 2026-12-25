# Feature timing audit

Prediction cutoff: 12:00 UTC on the day before departure (D-1). Based on reading
`src/features/` and `src/data/policy.py`; no outside publication records were checked.

| Inputs | Source | Known by the cutoff? | Caveat for the report |
|---|---|---|---|
| Airline, airports, route, flight number, scheduled times, duration, distance | Schedule | Yes | The 2015 file stands in for the advance timetable, so later schedule changes are not visible |
| Weekday, hour, season, holiday, weekend | Calendar | Yes | |
| Departures and arrivals per airport hour and day, peak flag | Full schedule, including later cancellations | Yes, under the same timetable assumption | Flights added after the cutoff would be counted |
| Delay rates and mean delay, 7-day, 30-day and expanding | Outcomes up to D-2 | Yes, under a simulated publication delay | Real publication times are not available |
| 14 added history statistics (`src/improve.py`) | Outcomes up to D-4 | Yes, for departure delays below about 48 hours | |
| Duration fill value and category codes | Training period only | Yes | |

## Problems found in the original setup

- **No gap between periods.** Training ran to 30 September and validation started 1 October,
  although the last days' outcomes would not be known when predicting 1 October.
  `src/improve.py` and `src/improve_ga.py` leave a gap.
- **Unseen months.** The Transformer learned January to June, so every later month is unknown
  to it. `src/improve_ga.py` drops that embedding and uses a cyclical month.
- **Calendar values outside training.** November and December, and their day-of-year values,
  never appear in training. `src/improve.py` uses a cyclical month instead.

The optional two-hour experiment (`src/shorthorizon.py`) is a different task and is not
covered by this table.
