import numpy as np

from src.two_hour_final import Data


def test_columns_come_back_in_the_order_asked_for():
    data = Data.__new__(Data)
    data.parts = [np.arange(12.).reshape(3, 4), 100 + np.arange(6.).reshape(3, 2)]
    whole = np.concatenate(data.parts, axis=1)
    for cols in ([0, 2, 5], [5, 0, 3], [4, 1], [2]):
        assert np.array_equal(data.rows(np.array([0, 2]), np.array(cols)), whole[[0, 2]][:, cols])
