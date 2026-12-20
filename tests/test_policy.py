from datetime import date, datetime, timedelta, timezone

import pytest

from src.data.policy import history_allowed, history_bounds, issue_time, verify_split


def test_history_boundary():
    day = date(2015, 6, 10)
    issue = datetime(2015, 6, 9, 12, tzinfo=timezone.utc)
    assert issue_time(day) == issue
    assert history_allowed(day, date(2015, 6, 8), issue)
    assert not history_allowed(day, date(2015, 6, 8), issue + timedelta(seconds=1))
    for d in [9, 10, 11]:
        assert not history_allowed(day, date(2015, 6, d), issue)
    assert not history_allowed(day, date(2015, 6, 8), None)
    with pytest.raises(ValueError):
        history_allowed(day, date(2015, 6, 8), issue.replace(tzinfo=None))


def test_inclusive_windows():
    assert history_bounds(date(2015, 6, 10), 7) == (date(2015, 6, 2), date(2015, 6, 8))
    assert history_bounds(date(2015, 1, 1), 30) == (date(2014, 12, 1), date(2014, 12, 30))


def test_split_rejects_drift(tmp_path):
    path = tmp_path / "splits.parquet"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="cohort"):
        verify_split(path)
