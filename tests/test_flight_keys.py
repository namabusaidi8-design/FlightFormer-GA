import zipfile

import numpy as np
import polars as pl
import pytest

from src.flight_keys import check_overlap, flight_keys, select_archives
from src.unseen_2016 import BTS, read_bts

HEADER = [*BTS, "Reporting_Airline", "Flight_Number_Reporting_Airline"]


def record(month=4, day=1, number=10, origin="ATL"):
    row = dict(Year=2016, Month=month, DayofMonth=day, DayOfWeek=5, Tail_Number="N1", Origin=origin, Dest="ORD", CRSDepTime="0900", CRSArrTime="1000", CRSElapsedTime="120.00", DepDelay="5.00", ArrDelay="1.00",
               TaxiOut="10.00", Cancelled="0.00", Distance="606.00", Reporting_Airline="DL", Flight_Number_Reporting_Airline=number)
    return ",".join(str(row[c]) for c in HEADER)


def archive(folder, name, rows):
    with zipfile.ZipFile(folder / name, "w") as z:
        z.writestr("flights.csv", "\n".join([",".join(HEADER), *rows]) + "\n")


def test_good_month_is_read_and_counted(tmp_path):
    archive(tmp_path, "a.zip", [record(number=1), record(number=2)])
    manifest = []
    assert read_bts(tmp_path, (4,), manifest).height == 2 and manifest[0]["used"] == 2


def test_duplicate_archive_missing_month_and_bad_records_stop_the_read(tmp_path):
    archive(tmp_path, "a.zip", [record()])
    archive(tmp_path, "b.zip", [record()])
    with pytest.raises(ValueError, match="both"):
        select_archives(tmp_path, (4,))
    with pytest.raises(ValueError, match="No archive"):
        select_archives(tmp_path, (5,))
    for rows, message in (([record(), record(month=5, number=2)], "outside"), ([record(), record()], "repeated")):
        (tmp_path / "b.zip").unlink(missing_ok=True)
        archive(tmp_path, "a.zip", rows)
        with pytest.raises(ValueError, match=message):
            read_bts(tmp_path, (4,))
    archive(tmp_path, "a.zip", [record(), record(number=2) + ",extra,extra"])
    with pytest.raises(Exception):
        read_bts(tmp_path, (4,))


def month():
    frame = pl.DataFrame(dict(YEAR=[2016] * 4, MONTH=[6] * 4, DAY=[1, 1, 2, 2], AIRLINE=["AA", "DL", "AA", "DL"], FLIGHT_NUMBER=[1, 2, 3, 4], ORIGIN_AIRPORT=["ATL"] * 4, DESTINATION_AIRPORT=["ORD"] * 4,
                              SCHEDULED_DEPARTURE=[900] * 4, SCHEDULED_ARRIVAL=[1000] * 4))
    return flight_keys(frame), np.array([0, 0, 1, 0]), np.arange(4.)


def test_gate_catches_swaps_repeats_and_changed_values():
    keys, y, x = month()
    assert check_overlap(keys, keys, y, y, [("x", x, x, False)]) == {"x": 1.}
    with pytest.raises(ValueError, match="different flight"):  # rows 0 and 1 have the same label
        check_overlap(keys[[1, 0, 2, 3]], keys, y, y)
    with pytest.raises(ValueError, match="repeated"):
        check_overlap(keys[[0, 0, 2, 3]], keys, y, y)
    with pytest.raises(ValueError, match="agree"):
        check_overlap(keys, keys, y, y, [("x", x + np.array([0, 0, 0, 1]), x, False)])
