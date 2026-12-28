"""Checks on the 2016 source files: which archive holds which month, a stable identity for every flight, and a gate for rebuilt months.

    python -m src.flight_keys archives [folder]    # manifest of the monthly zips; stops on any problem
    python -m src.flight_keys identify [folder]    # stores keys.npy beside every built period and proves the rows are the same flights
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

C = pl.col
KEY = ["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL"]
LETTERS = {c: i for i, c in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
# A rebuilt month may differ slightly from its first version because the first days had a shorter look-back.
CATEGORICAL_AGREEMENT, NUMERIC_AGREEMENT = 1., .999


def number(column, width):
    """Carrier and airport codes as whole numbers, the same in every run."""
    known = {v: sum(LETTERS[c] * 36 ** i for i, c in enumerate(reversed(v))) for v in column.unique().to_list()}
    if any(len(v) != width for v in known):
        raise ValueError(f"Unexpected codes in {column.name}")
    return column.replace_strict(known, return_dtype=pl.Int64).to_numpy()


def flight_keys(frame):
    """Two whole numbers per flight: date, carrier, number and departure; then origin, destination and arrival."""
    get = lambda c: frame[c].cast(pl.Int64).to_numpy()
    date = get("YEAR") * 10_000 + get("MONTH") * 100 + get("DAY")
    first = ((date * 1296 + number(frame["AIRLINE"], 2)) * 10_000 + get("FLIGHT_NUMBER")) * 2500 + get("SCHEDULED_DEPARTURE")
    second = (number(frame["ORIGIN_AIRPORT"], 3) * 46_656 + number(frame["DESTINATION_AIRPORT"], 3)) * 2500 + get("SCHEDULED_ARRIVAL")
    return np.column_stack([first, second])


def require_unique(keys):
    order = np.lexsort(keys.T)
    same = (np.diff(keys[order], axis=0) == 0).all(axis=1)
    if same.any():
        raise ValueError(f"{int(same.sum())} repeated flights, first key {keys[order][:-1][same][0].tolist()}")


# ---- archives ---------------------------------------------------------------------------------
def month_of(path):
    """(year, month) of the first record, without reading the whole file."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"{path.name}: expected one CSV, found {len(names)}")
        with z.open(names[0]) as f:
            head = pl.read_csv(io.BytesIO(f.readline() + f.readline()), infer_schema=False)
    return int(head["Year"][0]), int(head["Month"][0])


def select_archives(folder, months, year=2016):
    """Exactly one archive per requested month."""
    found = {}
    for path in sorted(Path(folder).glob("*.zip")):
        y, m = month_of(path)
        if y == year and m in months:
            if m in found:
                raise ValueError(f"Month {m} is in both {found[m].name} and {path.name}")
            found[m] = path
    if set(found) != set(months):
        raise ValueError(f"No archive for months {sorted(set(months) - set(found))} of {year}")
    return found


def read_records(path, wanted):
    """The wanted columns. Any line with the wrong number of fields, or bytes that are not UTF-8, stops the read."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        body = z.read(name)
    header = body[:body.index(b"\n")].decode().strip().replace('"', "").split(",")
    lines = body.count(b"\n") + (not body.endswith(b"\n")) - 1
    frame = pl.read_csv(body, columns=[c for c in header if c in wanted], infer_schema=False, encoding="utf8", truncate_ragged_lines=False)
    if frame.height != lines:
        raise ValueError(f"{path.name}: {lines} lines but {frame.height} records")
    return frame


def check_month(frame, path, year, month):
    """Counts for the manifest, after the month passed every check."""
    if frame.select(((C("YEAR") != year) | (C("MONTH") != month) | C("YEAR").is_null() | C("MONTH").is_null()).any()).item():
        raise ValueError(f"{path.name}: records outside {year}-{month:02d}")
    missing = [c for c in KEY + ["CANCELLED"] if frame[c].null_count()]
    if missing:
        raise ValueError(f"{path.name}: empty values in {missing}")
    require_unique(flight_keys(frame))
    kept = frame.filter((C("CANCELLED") == 0) & C("DEPARTURE_DELAY").is_not_null()).height
    cancelled = frame.filter(C("CANCELLED") == 1).height
    return dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), year=year, month=month, flights=frame.height, cancelled=cancelled, no_departure_delay=frame.height - cancelled - kept, used=kept)


# ---- rebuilt months ---------------------------------------------------------------------------
def check_overlap(keys, old_keys, y, old_y, columns=()):
    """columns: (name, new values, old values, categorical). Raises on any unexpected difference."""
    if len(keys) != len(old_keys):
        raise ValueError(f"Rebuilt month has {len(keys)} flights, expected {len(old_keys)}")
    require_unique(keys)
    if not np.array_equal(keys, old_keys):
        raise ValueError(f"{int((keys != old_keys).any(axis=1).sum())} rows hold a different flight")
    if not np.array_equal(y, old_y):
        raise ValueError("Delay labels differ")
    result = {}
    for name, a, b, categorical in columns:
        a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        same = np.isclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True).reshape(len(a), -1).all(axis=1).mean()
        if same < (CATEGORICAL_AGREEMENT if categorical else NUMERIC_AGREEMENT):
            raise ValueError(f"{name}: only {same:.5f} of the values agree")
        result[name] = float(same)
    return result


def identify(folder):
    """Give the periods that were built before keys existed their keys. Date, schedule, distance and label must match row by row."""
    from src.extra_features import PERIODS
    from src.unseen_2016 import ORIGINAL, read_bts
    names = json.loads((ORIGINAL / "schema.json").read_text())["columns"]
    for place, (a, b) in PERIODS.items():
        if not (place / "meta.npz").exists():
            continue
        frame = read_bts(folder, tuple(range(a, b + 1))).filter((C("CANCELLED") == 0) & C("DEPARTURE_DELAY").is_not_null())
        meta, table, keys = np.load(place / "meta.npz"), np.load(place / "tabular.npy", mmap_mode="r"), flight_keys(frame)
        require_unique(keys)
        for column in ("DAY", "SCHEDULED_DEPARTURE", "SCHEDULED_ARRIVAL", "SCHEDULED_TIME", "DISTANCE"):
            source = frame[column].cast(pl.Float32).fill_null(np.nan).to_numpy()
            if len(source) != len(table) or not np.array_equal(source, np.asarray(table[:, names.index(column)]), equal_nan=True):
                raise ValueError(f"{place}: {column} does not match the source")
        if not np.array_equal(frame["DEPARTURE_DELAY"].to_numpy() >= 15, meta["y"] == 1) or not np.array_equal(frame["MONTH"].to_numpy(), meta["month"]):
            raise ValueError(f"{place}: labels do not match the source")
        np.save(place / "keys.npy", keys)
        print(place, len(keys), "flights identified, all unique", flush=True)


def main():
    folder = sys.argv[2] if len(sys.argv) > 2 else "data/raw/2016"
    if sys.argv[1] == "identify":
        return identify(folder)
    from src.unseen_2016 import read_bts
    manifest = []
    for month in range(1, 13):
        read_bts(folder, (month,), manifest)
        print(manifest[-1], flush=True)
    path = Path("results/two_hour_linked/archives.json")
    path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
