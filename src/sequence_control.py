"""XGBoost given the same per-flight and per-hour sequences as temporal attention, as plain columns."""
import numpy as np
from sklearn.metrics import average_precision_score

from src.live_features import HOUR, LEG
from src.two_hour_compare import SEEDS, WORK, fit_once
from src.two_hour_final import Data, Settings

NAMES = [f"LEG{i + 1}_{c}" for i in range(4) for c in LEG] + [f"HOUR{i + 1}_{c}" for i in range(4) for c in HOUR]


def flat(legs, hours):
    return np.concatenate([legs.reshape(len(legs), -1), hours.reshape(len(hours), -1)], axis=1).astype(np.float32)


class SequenceData(Data):
    """Table and live columns plus 44 sequence columns, with no Transformer output."""

    def __init__(self):
        super().__init__()
        path = WORK / "sequence_columns.npy"
        if not path.exists():
            legs, hours = (np.load(WORK / f, mmap_mode="r") for f in ("legs.npy", "hours.npy"))
            out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(legs), len(NAMES)))
            for i in range(0, len(legs), 500_000):
                out[i:i + 500_000] = flat(np.asarray(legs[i:i + 500_000]), np.asarray(hours[i:i + 500_000]))
            out.flush()
        self.parts[2] = np.load(path, mmap_mode="r")
        self.columns = self.columns[:self.sizes[0]] + NAMES
        self.sizes = [self.sizes[0], len(NAMES)]


def main():
    data = SequenceData()
    yo = data.y[data.october]
    for seed in SEEDS:
        saved = fit_once(data, "model_xgboost_sequence", [1] * len(data.columns), 0., seed, Settings)
        print(seed, average_precision_score(yo, saved["october"]), flush=True)


if __name__ == "__main__":
    main()
