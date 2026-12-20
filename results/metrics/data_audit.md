# Phase 1 Data Audit

- Generated UTC 2026-12-20T10:19:30.180135+00:00
- Polars 2.2.0
- Missing scheduled duration after cleaning: 1
- Both airport fields verified against airports.csv after mapping. Zero null or invalid codes.
- All numeric IDs below mapped. Original IATA values preserved.
- BTS October 2015 source and pinned archive hash are in src/data/crosswalk.py.

- Raw rows: 5,819,079
- Processed rows: 5,729,195
- Cancelled flights: 89,884
- Diverted flights: 15,187
- Duplicate rows: 0
- Delayed-flight rate: 0.184232

## Source Provenance

- Dataset: Kaggle 2015 Flight Delays and Cancellations
- Source URL: https://www.kaggle.com/datasets/usdot/flight-delays
- Local file modification times below are filesystem metadata, not independently verified download dates.

| File | Bytes | Local modified time | SHA-256 |
|---|---:|---|---|
| `data\raw\flights.csv` | 592,406,591 | 2026-12-19T21:32:11.656510+00:00 | `afa4e42188b113dd69427a3fbd00a4b6979c6235c866f963c2899d18a3403a83` |
| `data\raw\airlines.csv` | 359 | 2026-12-19T21:32:02.340877+00:00 | `ec54f453260c2a46fc76d497ab0eb0a4c13724b566fba8a7ce3bb8ad712acca3` |
| `data\raw\airports.csv` | 23,867 | 2026-12-19T21:32:02.368407+00:00 | `23c4cea98c318225bd923b2068ead8af089845071f79fd9ea0037ba6a61cd4e2` |
| `data\raw\bts_airport_ids.csv` | 3,091 | 2026-12-20T10:04:08.783407+00:00 | `34a23ed7c6e3dcac44c5fddd185ddcf6c347b0b250ae04c3821948e24cfc01ea` |
| `configs\data.yaml` | 437 | 2026-12-20T07:48:58.243686+00:00 | `f79830b6a85c08c36c09e6c490dbec35eeaa64f42e0d450225f6cbfa80c5964d` |
| `src\data\pipeline.py` | 21,656 | 2026-12-20T10:18:44.158768+00:00 | `a9a744f7a78dff54bfda0b98be76cff26b2a100c4a29c11a6ea624b29533f6a7` |
| `src\data\crosswalk.py` | 1,618 | 2026-12-20T10:04:07.396835+00:00 | `2efd91d963357ab053f2b99b9b8c4130c1f3608ba60d79c3fdf0dc287f10afba` |
| `src\data\policy.py` | 2,153 | 2026-12-20T10:18:44.154808+00:00 | `911e5feb3f711eb7cafe4b84848bc3e159a6e00fd4e5f5803a578b05a17d88c0` |

## Lookup Tables

- `data\raw\airlines.csv`: 14 rows; columns: IATA_CODE, AIRLINE
- `data\raw\airports.csv`: 322 rows; columns: IATA_CODE, AIRPORT, CITY, STATE, COUNTRY, LATITUDE, LONGITUDE
- `data\raw\bts_airport_ids.csv`: 307 rows; columns: AIRPORT_ID, IATA_CODE

## Generated Artifacts

| File | Bytes | SHA-256 |
|---|---:|---|
| `data\processed\flights.parquet` | 62,642,688 | `6f4c387c98dfed8c9c94886b802be8b895705fddec4dab38cba712df9479dd89` |
| `data\processed\splits.parquet` | 15,502,958 | `297ce34368f6a21075c56846f8621242b25f00f9c5522b73fbc2b4234c8ca009` |

## Processed Partition Counts

| Partition | Rows |
|---|---:|
| ga_fit | 1,021,396 |
| ga_score | 462,871 |
| test | 934,540 |
| train_transformer | 2,826,677 |
| validation | 483,711 |

## Missing Values

- `YEAR`: 0
- `MONTH`: 0
- `DAY`: 0
- `DAY_OF_WEEK`: 0
- `AIRLINE`: 0
- `FLIGHT_NUMBER`: 0
- `TAIL_NUMBER`: 14,721
- `ORIGIN_AIRPORT`: 0
- `DESTINATION_AIRPORT`: 0
- `SCHEDULED_DEPARTURE`: 0
- `DEPARTURE_TIME`: 86,153
- `DEPARTURE_DELAY`: 86,153
- `TAXI_OUT`: 89,047
- `WHEELS_OFF`: 89,047
- `SCHEDULED_TIME`: 6
- `ELAPSED_TIME`: 105,071
- `AIR_TIME`: 105,071
- `DISTANCE`: 0
- `WHEELS_ON`: 92,513
- `TAXI_IN`: 92,513
- `SCHEDULED_ARRIVAL`: 0
- `ARRIVAL_TIME`: 92,513
- `ARRIVAL_DELAY`: 105,071
- `DIVERTED`: 0
- `CANCELLED`: 0
- `CANCELLATION_REASON`: 5,729,195
- `AIR_SYSTEM_DELAY`: 4,755,640
- `SECURITY_DELAY`: 4,755,640
- `AIRLINE_DELAY`: 4,755,640
- `LATE_AIRCRAFT_DELAY`: 4,755,640
- `WEATHER_DELAY`: 4,755,640

## Airport Identifier Audit

- IATA airport lookup available: True
- Numeric BTS ID lookup available: True
- Unmapped IATA origin codes: 0
- Unmapped IATA destination codes: 0
- Numeric origin identifiers: 486,165 rows / 306 unique IDs
- Numeric destination identifiers: 486,165 rows / 307 unique IDs
- Unmapped numeric origin IDs: 0 unique; 0 rows
- Unmapped numeric destination IDs: 0 unique; 0 rows

| Month | Origin IATA rows | Origin numeric rows | Destination IATA rows | Destination numeric rows |
|---:|---:|---:|---:|---:|
| 1 | 469,968 | 0 | 469,968 | 0 |
| 2 | 429,191 | 0 | 429,191 | 0 |
| 3 | 504,312 | 0 | 504,312 | 0 |
| 4 | 485,151 | 0 | 485,151 | 0 |
| 5 | 496,993 | 0 | 496,993 | 0 |
| 6 | 503,897 | 0 | 503,897 | 0 |
| 7 | 520,718 | 0 | 520,718 | 0 |
| 8 | 510,536 | 0 | 510,536 | 0 |
| 9 | 464,946 | 0 | 464,946 | 0 |
| 10 | 0 | 486,165 | 0 | 486,165 |
| 11 | 467,972 | 0 | 467,972 | 0 |
| 12 | 479,230 | 0 | 479,230 | 0 |

## Monthly Counts

| Month | Flights |
|---:|---:|
| 1 | 469,968 |
| 2 | 429,191 |
| 3 | 504,312 |
| 4 | 485,151 |
| 5 | 496,993 |
| 6 | 503,897 |
| 7 | 520,718 |
| 8 | 510,536 |
| 9 | 464,946 |
| 10 | 486,165 |
| 11 | 467,972 |
| 12 | 479,230 |
