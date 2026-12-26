import numpy as np
import polars as pl

from src import live_features as live


def schedule(rows=3000, seed=3):
    """Aircraft hopping between three airports in one time zone."""
    rng = np.random.default_rng(seed)
    out = []
    for tail in range(rows // 20):
        at = rng.integers(3)
        for day in (1, 2, 3, 4):
            minute = int(rng.integers(300, 420))
            for _ in range(5):
                to = (at + rng.integers(1, 3)) % 3
                time = int(rng.integers(60, 120))
                out.append((1, day, "xy"[tail % 2], f"n{tail}", ["ATL", "B", "C"][at], ["ATL", "B", "C"][to],
                            minute, minute + time, time, int(rng.integers(-10, 150)), int(rng.integers(-10, 150)), 12))
                minute, at = minute + time + int(rng.integers(30, 90)), to
    hhmm = lambda m: m // 60 * 100 + m % 60
    return pl.DataFrame([(*r[:6], hhmm(r[6]), hhmm(r[7]), *r[8:]) for r in out], schema=live.RAW, orient="row")


def test_changing_the_future_changes_nothing():
    raw = schedule()
    base, legs, hours = live.build(raw, {}, sequences=True)
    dep = raw.select((pl.col("DAY") * 1440 + live.clock("SCHEDULED_DEPARTURE"))).to_series().to_numpy()
    dd, ad, t = (raw[c].to_numpy() for c in ("DEPARTURE_DELAY", "ARRIVAL_DELAY", "SCHEDULED_TIME"))
    used = 0
    for i in range(50, raw.height, 211):
        cut = dep[i] - live.CUTOFF
        changed = raw.with_columns(
            pl.Series("DEPARTURE_DELAY", np.where(dep + dd > cut, dd + 700, dd)),
            pl.Series("ARRIVAL_DELAY", np.where(dep + t + ad > cut, ad + 700, ad)),
            pl.Series("TAXI_OUT", np.where(dep + dd + 12 > cut, 99, 12)))
        after, new_legs, new_hours = live.build(changed, {}, sequences=True)
        np.testing.assert_array_equal(new_legs[i], legs[i])
        np.testing.assert_array_equal(new_hours[i], hours[i])
        for name in base:
            np.testing.assert_equal(after[name][i], base[name][i], err_msg=name)
            used += np.isfinite(base[name][i])
    assert used > 100 and legs[:, :, 1:4].any(axis=(0, 1)).all() and hours.any()

