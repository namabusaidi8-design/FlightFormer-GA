"""Day-ahead cutoff and immutable 2015 cohort checks."""
from datetime import date, datetime, time, timedelta, timezone
import hashlib
from pathlib import Path

import io

RAW_SHA256 = "afa4e42188b113dd69427a3fbd00a4b6979c6235c866f963c2899d18a3403a83"
SPLIT_SHA256 = "297ce34368f6a21075c56846f8621242b25f00f9c5522b73fbc2b4234c8ca009"


def issue_time(day: date) -> datetime:
    """D is the scheduled departure date at the origin."""
    return datetime.combine(day - timedelta(days=1), time(12), timezone.utc)


def history_bounds(day: date, days: int) -> tuple[date, date]:
    """Inclusive scheduled dates. Also enforce observed availability."""
    if days < 1:
        raise ValueError("Window must be positive")
    end = day - timedelta(days=2)
    return end - timedelta(days=days - 1), end


def history_allowed(day: date, source_day: date, available_at: datetime | None) -> bool:
    if available_at is None:
        return False
    if available_at.utcoffset() is None:
        raise ValueError("Availability time must include a timezone")
    return source_day <= day - timedelta(days=2) and available_at <= issue_time(day)


def verify_split(path):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SPLIT_SHA256:
            raise ValueError("Split differs from the pinned 2015 cohort")


def verify_cohort(clean, raw_hash):
    if raw_hash != RAW_SHA256:
        raise ValueError("Unexpected flights.csv hash or row ordering")
    labels = ["train_transformer"] * 6 + ["ga_fit"] * 2 + ["ga_score", "validation", "test", "test"]
    expected = clean["MONTH"].replace_strict(dict(enumerate(labels, 1)))
    if not expected.equals(clean["SPLIT"]):
        raise ValueError("Unexpected chronological partition")
    # Check the exact IDs and labels before replacing either existing artifact.
    buffer = io.BytesIO()
    clean.select("FLIGHT_ID", "SPLIT").write_parquet(buffer)
    if hashlib.sha256(buffer.getbuffer()).hexdigest() != SPLIT_SHA256:
        raise ValueError("Cohort or serialization differs. Review before publishing.")
