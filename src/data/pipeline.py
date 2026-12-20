import hashlib
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import yaml

from .policy import verify_cohort, verify_split


LEAKAGE_COLUMNS = frozenset(
    {
        "DEPARTURE_TIME",
        "DEPARTURE_DELAY",
        "WHEELS_OFF",
        "TAXI_OUT",
        "AIR_TIME",
        "ELAPSED_TIME",
        "ARRIVAL_TIME",
        "ARRIVAL_DELAY",
        "TAXI_IN",
        "WHEELS_ON",
        "AIR_SYSTEM_DELAY",
        "SECURITY_DELAY",
        "AIRLINE_DELAY",
        "LATE_AIRCRAFT_DELAY",
        "WEATHER_DELAY",
        "CANCELLED",
        "CANCELLATION_REASON",
        "DIVERTED",
    }
)


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def assert_no_leakage(columns):
    leaked = sorted(set(columns).intersection(LEAKAGE_COLUMNS))
    if leaked:
        raise ValueError(f"Leakage-blocked columns reached feature matrix: {', '.join(leaked)}")


SCHEDULE = {
    "YEAR", "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE", "FLIGHT_NUMBER",
    "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE",
    "SCHEDULED_ARRIVAL", "SCHEDULED_TIME", "DISTANCE",
}


def validate_features(columns, *, synthetic=False):
    assert_no_leakage(columns)
    allowed = {"x1", "x2"} if synthetic else SCHEDULE
    invalid = set(columns) - allowed
    if invalid or not columns or len(set(columns)) != len(columns):
        raise ValueError(f"Invalid feature selection: {sorted(invalid)}")


def month_partition(month):
    if 1 <= month <= 6:
        return "train_transformer"
    if month in (7, 8):
        return "ga_fit"
    if month == 9:
        return "ga_score"
    if month == 10:
        return "validation"
    if month in (11, 12):
        return "test"
    raise ValueError(f"Invalid month: {month}")


def read_numeric_airport_map(path):
    path = Path(path)
    if not path.exists():
        return {}
    lookup = pl.read_csv(path, infer_schema=False)
    required = {"AIRPORT_ID", "IATA_CODE"}
    if not required.issubset(lookup.columns):
        raise ValueError(
            "Numeric airport lookup must contain AIRPORT_ID and IATA_CODE columns"
        )
    if not lookup.height or lookup.filter(
        ~pl.col("AIRPORT_ID").str.contains(r"^[0-9]+$").fill_null(False)
        | ~pl.col("IATA_CODE").str.contains(r"^[A-Z]{3}$").fill_null(False)
    ).height:
        raise ValueError("Empty or invalid airport mapping")
    lookup = lookup.with_columns(
        pl.col("AIRPORT_ID").cast(pl.String),
        pl.col("IATA_CODE").cast(pl.String),
    )
    if lookup.group_by("AIRPORT_ID").len().filter(pl.col("len") > 1).height:
        raise ValueError("Numeric airport lookup contains duplicate AIRPORT_ID values")
    return dict(zip(lookup["AIRPORT_ID"], lookup["IATA_CODE"]))


def normalize_airport_identifiers(frame, numeric_lookup_path):
    numeric_map = read_numeric_airport_map(numeric_lookup_path)
    if not numeric_map:
        return frame

    expressions = []
    for column in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        if column in frame.columns:
            values = pl.col(column).cast(pl.String)
            expressions.append(
                values.replace_strict(
                    numeric_map, default=values, return_dtype=pl.String
                ).alias(column)
            )
    return frame.with_columns(expressions)


def read_flights(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw flights file not found: {path}. Place the Kaggle flights.csv at this location."
        )
    strings = {"AIRLINE", "TAIL_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
               "CANCELLATION_REASON"}
    expected = SCHEDULE | LEAKAGE_COLUMNS | {"TAIL_NUMBER"}
    headers = pl.read_csv(path, n_rows=0).columns
    if set(headers) != expected:
        raise ValueError(f"Unexpected flight schema: {set(headers) ^ expected}")
    frame = pl.read_csv(path, schema={
        name: pl.String if name in strings else pl.Int64 for name in headers
    })
    if frame.select("MONTH", "CANCELLED", "YEAR").null_count().row(0) != (0, 0, 0):
        raise ValueError("Missing required flight metadata")
    if not frame["CANCELLED"].is_in([0, 1]).all() or not (frame["YEAR"] == 2015).all():
        raise ValueError("Expected 2015 flights with binary cancellation flags")
    return frame


def build_processed_flights(frame, numeric_airport_lookup_path=None):
    required = {"MONTH", "DEPARTURE_DELAY", "CANCELLED"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required flight columns: {', '.join(missing)}")

    if numeric_airport_lookup_path:
        frame = normalize_airport_identifiers(frame, numeric_airport_lookup_path)
    frame = frame.with_row_index("FLIGHT_ID")
    frame = frame.with_columns(
        pl.col("DEPARTURE_DELAY").cast(pl.Float64, strict=False).alias("DEPARTURE_DELAY"),
        pl.col("CANCELLED").cast(pl.Int64, strict=False).alias("CANCELLED"),
    )
    clean = (
        frame.filter(pl.col("CANCELLED").fill_null(1).eq(0))
        .filter(pl.col("DEPARTURE_DELAY").is_not_null())
        .with_columns(
            pl.col("DEPARTURE_DELAY")
            .cast(pl.Float64, strict=False)
            .ge(15)
            .cast(pl.Int8)
            .alias("IS_DELAYED")
        )
    )
    clean = clean.with_columns(
        pl.col("MONTH").cast(pl.Int64, strict=False).alias("MONTH"),
        pl.col("MONTH").cast(pl.Int64, strict=False).map_elements(month_partition, return_dtype=pl.String).alias("SPLIT"),
    )
    blocked_present = sorted(set(clean.columns).intersection(LEAKAGE_COLUMNS))
    clean = clean.drop(blocked_present)
    if "TAIL_NUMBER" in clean.columns:
        clean = clean.drop("TAIL_NUMBER")
    assert_no_leakage(clean.columns)
    return clean


def build_audit(frame, clean):
    missing = (
        frame.select([pl.col(column).is_null().sum().alias(column) for column in frame.columns])
        .row(0, named=True)
    )
    monthly = (
        frame.group_by("MONTH")
        .len()
        .sort("MONTH")
        .select(["MONTH", "len"])
        .rename({"len": "flight_count"})
    )
    audit = {
        "raw_row_count": frame.height,
        "processed_row_count": clean.height,
        "missing_values": missing,
        "cancelled_count": int(frame.select(pl.col("CANCELLED").cast(pl.Int64, strict=False).eq(1).sum()).item()),
        "diverted_count": int(frame.select(pl.col("DIVERTED").cast(pl.Int64, strict=False).eq(1).sum()).item()) if "DIVERTED" in frame.columns else 0,
        "duplicate_row_count": frame.height - frame.unique().height,
        "monthly_counts": monthly.to_dicts(),
        "partition_counts": (
            clean.group_by("SPLIT").len().sort("SPLIT").to_dicts()
        ),
        "delayed_rate": float(clean.select(pl.col("IS_DELAYED").mean()).item()),
    }
    return audit


def audit_airports(frame, airports_path, numeric_lookup_path=None):
    airports_path = Path(airports_path)
    if not airports_path.exists():
        return {
            "iata_lookup_available": False,
            "numeric_lookup_available": False,
        }

    airport_lookup = pl.read_csv(airports_path)
    if "IATA_CODE" not in airport_lookup.columns:
        raise ValueError("Airport lookup CSV must contain IATA_CODE")

    valid_codes = set(airport_lookup["IATA_CODE"].drop_nulls().cast(pl.String).to_list())
    result = {"iata_lookup_available": True}
    numeric_map = read_numeric_airport_map(numeric_lookup_path) if numeric_lookup_path else {}
    result["numeric_lookup_available"] = bool(numeric_map)

    for column in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        if column not in frame.columns:
            continue
        values = frame.select(pl.col(column).cast(pl.String).alias("value"))
        iata = values.filter(pl.col("value").str.contains(r"^[A-Z]{3}$", strict=False))
        numeric = values.filter(pl.col("value").str.contains(r"^[0-9]+$", strict=False))
        unmapped_iata = iata.filter(~pl.col("value").is_in(valid_codes)).height
        numeric_values = set(numeric["value"].unique().to_list())
        result[f"unmapped_iata_{column.lower()}_count"] = int(unmapped_iata)
        result[f"numeric_{column.lower()}_row_count"] = int(numeric.height)
        result[f"numeric_{column.lower()}_unique_count"] = len(numeric_values)
        result[f"unmapped_numeric_{column.lower()}_ids"] = sorted(
            numeric_values.difference(numeric_map)
        )
        result[f"unmapped_numeric_{column.lower()}_row_count"] = int(
            numeric.filter(~pl.col("value").is_in(list(numeric_map))).height
        )
    result["airport_format_by_month"] = (
        frame.group_by("MONTH")
        .agg(
            pl.col("ORIGIN_AIRPORT")
            .cast(pl.String)
            .str.contains(r"^[A-Z]{3}$", strict=False)
            .sum()
            .alias("origin_iata_rows"),
            pl.col("ORIGIN_AIRPORT")
            .cast(pl.String)
            .str.contains(r"^[0-9]+$", strict=False)
            .sum()
            .alias("origin_numeric_rows"),
            pl.col("DESTINATION_AIRPORT")
            .cast(pl.String)
            .str.contains(r"^[A-Z]{3}$", strict=False)
            .sum()
            .alias("destination_iata_rows"),
            pl.col("DESTINATION_AIRPORT")
            .cast(pl.String)
            .str.contains(r"^[0-9]+$", strict=False)
            .sum()
            .alias("destination_numeric_rows"),
        )
        .sort("MONTH")
        .to_dicts()
    )
    return result


def file_records(paths):
    records = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            records.append({"path": str(path), "exists": False})
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        stat = path.stat()
        records.append(
            {
                "path": str(path),
                "exists": True,
                "size_bytes": stat.st_size,
                "modified_time": stat.st_mtime,
                "sha256": digest.hexdigest(),
            }
        )
    return records


def audit_lookup_files(airlines_path, airports_path):
    summaries = []
    for path in (airlines_path, airports_path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Required lookup CSV not found: {path}")
        table = pl.read_csv(path)
        summaries.append(
            {
                "path": str(path),
                "row_count": table.height,
                "columns": table.columns,
            }
        )
    if not {"IATA_CODE", "AIRLINE"}.issubset(summaries[0]["columns"]):
        raise ValueError("Airline lookup must contain IATA_CODE and AIRLINE")
    if not {"IATA_CODE", "AIRPORT"}.issubset(summaries[1]["columns"]):
        raise ValueError("Airport lookup must contain IATA_CODE and AIRPORT")
    return summaries


def audit_numeric_lookup_file(path):
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    table = pl.read_csv(path, infer_schema=False)
    if not {"AIRPORT_ID", "IATA_CODE"}.issubset(table.columns):
        raise ValueError(
            "Numeric airport lookup must contain AIRPORT_ID and IATA_CODE columns"
        )
    return {
        "path": str(path),
        "row_count": table.height,
        "columns": table.columns,
    }


def write_audit(path, audit):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 1 Data Audit",
        "",
        f"- Generated UTC {datetime.now(timezone.utc).isoformat()}",
        f"- Polars {pl.__version__}",
        f"- Missing scheduled duration after cleaning: {audit['remaining_missing']}",
        "- Both airport fields verified against airports.csv after mapping. Zero null or invalid codes.",
        "- All numeric IDs below mapped. Original IATA values preserved.",
        "- BTS October 2015 source and pinned archive hash are in src/data/crosswalk.py.",
        "",
        f"- Raw rows: {audit['raw_row_count']:,}",
        f"- Processed rows: {audit['processed_row_count']:,}",
        f"- Cancelled flights: {audit['cancelled_count']:,}",
        f"- Diverted flights: {audit['diverted_count']:,}",
        f"- Duplicate rows: {audit['duplicate_row_count']:,}",
        f"- Delayed-flight rate: {audit['delayed_rate']:.6f}",
        "",
        "## Source Provenance",
        "",
        f"- Dataset: {audit['dataset_name']}",
        f"- Source URL: {audit['dataset_url']}",
        "- Local file modification times below are filesystem metadata, not independently verified download dates.",
        "",
        "| File | Bytes | Local modified time | SHA-256 |",
        "|---|---:|---|---|",
    ]
    for record in audit["source_files"]:
        if record["exists"]:
            modified = datetime.fromtimestamp(
                record["modified_time"], tz=timezone.utc
            ).isoformat()
            lines.append(
                f"| `{record['path']}` | {record['size_bytes']:,} | {modified} | `{record['sha256']}` |"
            )
        else:
            lines.append(f"| `{record['path']}` | Missing | - | - |")
    lines.extend(["", "## Lookup Tables", ""])
    lines.extend(
        f"- `{lookup['path']}`: {lookup['row_count']:,} rows; columns: {', '.join(lookup['columns'])}"
        for lookup in audit["lookup_files"]
    )
    numeric_lookup_file = audit["numeric_lookup_file"]
    if numeric_lookup_file:
        lines.append(
            f"- `{numeric_lookup_file['path']}`: {numeric_lookup_file['row_count']:,} rows; "
            f"columns: {', '.join(numeric_lookup_file['columns'])}"
        )
    else:
        lines.append("- Numeric BTS airport-ID lookup file: not provided")
    lines.extend(["", "## Generated Artifacts", "", "| File | Bytes | SHA-256 |", "|---|---:|---|"])
    lines.extend(
        f"| `{record['path']}` | {record['size_bytes']:,} | `{record['sha256']}` |"
        for record in audit["generated_files"]
    )
    lines.extend(["", "## Processed Partition Counts", "", "| Partition | Rows |", "|---|---:|"])
    lines.extend(
        f"| {row['SPLIT']} | {row['len']:,} |"
        for row in audit["partition_counts"]
    )
    lines.extend(
        [
            "",
            "## Missing Values",
            "",
        ]
    )
    lines.extend(f"- `{column}`: {count:,}" for column, count in audit["missing_values"].items())
    airport_audit = audit["airport_lookup"]
    lines.extend(
        [
            "",
            "## Airport Identifier Audit",
            "",
            f"- IATA airport lookup available: {airport_audit['iata_lookup_available']}",
            f"- Numeric BTS ID lookup available: {airport_audit['numeric_lookup_available']}",
        ]
    )
    if airport_audit["iata_lookup_available"]:
        lines.append(
            f"- Unmapped IATA origin codes: {airport_audit['unmapped_iata_origin_airport_count']:,}"
        )
        lines.append(
            f"- Unmapped IATA destination codes: {airport_audit['unmapped_iata_destination_airport_count']:,}"
        )
        lines.append(
            f"- Numeric origin identifiers: {airport_audit['numeric_origin_airport_row_count']:,} rows / {airport_audit['numeric_origin_airport_unique_count']:,} unique IDs"
        )
        lines.append(
            f"- Numeric destination identifiers: {airport_audit['numeric_destination_airport_row_count']:,} rows / {airport_audit['numeric_destination_airport_unique_count']:,} unique IDs"
        )
        if not airport_audit["numeric_lookup_available"]:
            lines.append(
                "- Numeric IDs are unresolved; see the full ID list in the audit metadata."
            )
        for column, label in (
            ("origin_airport", "origin"),
            ("destination_airport", "destination"),
        ):
            unmapped_ids = airport_audit[f"unmapped_numeric_{column}_ids"]
            lines.append(
                f"- Unmapped numeric {label} IDs: {len(unmapped_ids):,} unique; "
                f"{airport_audit[f'unmapped_numeric_{column}_row_count']:,} rows"
            )
            if unmapped_ids:
                lines.append(
                    f"- Numeric {label} ID values: {', '.join(unmapped_ids)}"
                )
        lines.extend(
            [
                "",
                "| Month | Origin IATA rows | Origin numeric rows | Destination IATA rows | Destination numeric rows |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        lines.extend(
            f"| {row['MONTH']} | {row['origin_iata_rows']:,} | "
            f"{row['origin_numeric_rows']:,} | {row['destination_iata_rows']:,} | "
            f"{row['destination_numeric_rows']:,} |"
            for row in airport_audit["airport_format_by_month"]
        )
    lines.extend(["", "## Monthly Counts", "", "| Month | Flights |", "|---:|---:|"])
    lines.extend(f"| {row['MONTH']} | {row['flight_count']:,} |" for row in audit["monthly_counts"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_split_file(path, clean):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.select("FLIGHT_ID", "SPLIT").write_parquet(path)


def run(config_path="configs/data.yaml"):
    config = load_config(config_path)
    frame = read_flights(config["raw_flights"])
    airport_lookup_path = config.get("numeric_airport_lookup")
    clean = build_processed_flights(frame, airport_lookup_path)
    audit = build_audit(frame, clean)
    lookup_files = audit_lookup_files(
        config["raw_airlines"], config["raw_airports"]
    )
    airport_audit = audit_airports(
        frame, config["raw_airports"], airport_lookup_path
    )
    audit["airport_lookup"] = airport_audit
    audit["dataset_name"] = config["dataset_name"]
    audit["dataset_url"] = config["dataset_url"]
    source_paths = [
        config["raw_flights"],
        config["raw_airlines"],
        config["raw_airports"],
    ]
    if airport_lookup_path:
        source_paths.append(airport_lookup_path)
    audit["source_files"] = file_records(source_paths)
    audit["lookup_files"] = lookup_files
    audit["numeric_lookup_file"] = audit_numeric_lookup_file(airport_lookup_path)
    valid = pl.read_csv(config["raw_airports"])["IATA_CODE"].to_list()
    normalized = normalize_airport_identifiers(frame.select(
        "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"), airport_lookup_path) if airport_lookup_path else frame
    for field in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        if not normalized[field].is_in(valid).fill_null(False).all():
            raise ValueError(f"Missing or invalid {field} mapping. Run python -m src.data.crosswalk")
    if airport_audit["numeric_lookup_available"]:
        unresolved = (
            airport_audit["unmapped_numeric_origin_airport_ids"]
            + airport_audit["unmapped_numeric_destination_airport_ids"]
        )
        if unresolved:
            unresolved = sorted(set(unresolved))
            raise ValueError(
                f"Numeric airport lookup is incomplete: {len(unresolved)} unresolved "
                f"IDs (examples: {', '.join(unresolved[:20])})."
            )

    validate_features([n for n in clean.columns if n not in {"FLIGHT_ID", "IS_DELAYED", "SPLIT"}])
    if set(clean.columns) != SCHEDULE | {"FLIGHT_ID", "IS_DELAYED", "SPLIT"}:
        raise ValueError("Invalid modeling table schema")
    if clean["FLIGHT_ID"].n_unique() != clean.height or clean["SPLIT"].null_count():
        raise ValueError("Invalid flight identifiers or partitions")
    verify_cohort(clean, audit["source_files"][0]["sha256"])
    audit["source_files"].extend(file_records([config_path, "src/data/pipeline.py", "src/data/crosswalk.py", "src/data/policy.py"]))
    audit["remaining_missing"] = clean["SCHEDULED_TIME"].null_count()
    processed_path = Path(config["processed_flights"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean.write_parquet(processed_path)
    split_path = Path(config["split_file"])
    write_split_file(split_path, clean)
    verify_split(split_path)
    for path, expected in ((processed_path, clean), (split_path, clean.select("FLIGHT_ID", "SPLIT"))):
        saved = pl.read_parquet(path)
        if saved.schema != expected.schema or not saved.equals(expected):
            raise ValueError(f"Parquet read-back mismatch: {path}")
    audit["generated_files"] = file_records([processed_path, split_path])
    write_audit(config["audit_file"], audit)

    print(
        f"Phase 1: raw={audit['raw_row_count']:,}, "
        f"processed={audit['processed_row_count']:,}, "
        f"delayed_rate={audit['delayed_rate']:.6f}"
    )
    print(f"Parquet: {processed_path}")
    print(f"Splits: {config['split_file']}")
    print(f"Audit: {config['audit_file']}")
    return audit

