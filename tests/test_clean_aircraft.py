import numpy as np

from src.clean_aircraft import redact, suspects


def legs_with(ground, left=(0, 0, 0, 0)):
    legs = np.zeros((1, 4, 8), dtype=np.float16)
    legs[0, :, 0], legs[0, :, 6], legs[0, :, 2] = 1, np.array(ground) / 120, left
    return legs


def test_only_impossible_assignments_are_flagged():
    assert not suspects(legs_with([25, 40, 40, 40]), np.array([25.]))[0]
    assert suspects(legs_with([-30, 40, 40, 40]), np.array([np.nan]))[0]
    assert suspects(legs_with([40, 10, 40, 40]), np.array([40.]))[0]  # both flights still ahead
    assert not suspects(legs_with([40, 10, 40, 40], left=(1, 1, 1, 1)), np.array([40.]))[0]  # already happened


def test_every_aircraft_input_is_hidden():
    arrays = dict(legs=np.concatenate([legs_with([-30, 40, 40, 40]), legs_with([60, 60, 60, 60])]),
                  tabular=np.array([[20., 1.], [60., 1.]], dtype=np.float32), live=np.array([[5., 2.], [5., 2.]], dtype=np.float32))
    bad = redact(arrays, ["TURNAROUND", "DAY"], ["CHAIN_DEPTH", "ORIGIN_OVERDUE"])
    assert bad.tolist() == [True, False] and np.isnan(arrays["tabular"][0, 0]) and np.isnan(arrays["live"][0, 0])
    assert arrays["tabular"][0, 1] == 1 and not arrays["legs"][0].any() and arrays["legs"][1].any()
