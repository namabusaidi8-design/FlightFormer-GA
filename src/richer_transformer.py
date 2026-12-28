"""The same temporal FT-Transformer with the new inputs, and optional hiding of aircraft inputs during training.

    python -m src.richer_transformer search    # trained on 500,000 flights from January-June, scored on July
    python -m src.richer_transformer train     # full training on January-September (add 'current' or 'new' for one of the two)
"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src import flightformer2 as ff
from src.clean_aircraft import AIRCRAFT
from src.improve import LAG, OCTOBER_FIRST
from src.two_hour_compare import OUT, WORK

SETTING = dict(dim=32, layers=2, heads=4, dropout=0., lr=.004, ft=True, temporal=True)
NEW_SINGLE = ["AIRCRAFT_READY_LATE", "AIRCRAFT_ARRIVES_AFTER_CUTOFF", "AIRCRAFT_BUFFER", "FX_ORIGIN_WORST_CATEGORY", "WX_ORIGIN_THUNDER_3H"]
FOLDER = OUT / "richer"


def new_group(name):
    if name.startswith(("AIRCRAFT_", "TURN_")):
        return "new_aircraft_timing"
    if name.startswith(("LOAD_", "TREND_", "LIVE_")):
        return "new_airport_load"
    if name.startswith("HIST_"):
        return "new_history"
    return "new_" + "_".join(name.split("_")[:2]).lower()  # weather and forecast, origin and destination


class RicherSource(ff.Source):
    def __init__(self, raw="data/raw/flights.csv", new=True, hide=0.):
        super().__init__(raw)
        self.hide, self.rng, self.training = hide, np.random.default_rng(7), False
        self.more = []
        if new:
            names = json.loads((WORK / "extra.json").read_text()) + json.loads((WORK / "weather.json").read_text())
            self.more = [np.load(WORK / f, mmap_mode="r") for f in ("extra.npy", "weather.npy")]
            start = len(self.names)
            self.names = self.names + names
            for g in sorted({new_group(n) for n in names}):
                self.groups.append([start + i for i, n in enumerate(names) if new_group(n) == g])
                self.group_names[g] = [n for n in names if new_group(n) == g]
            self.single = ff.SINGLE + NEW_SINGLE
        self.aircraft = [i for i, n in enumerate(self.names) if n.startswith((*AIRCRAFT, "AIRCRAFT_"))]

    def values(self, index):
        return np.concatenate([super().values(index), *(m[index] for m in self.more)], axis=1)

    def batch(self, index):
        out = super().batch(index)
        if self.training and self.hide:  # all aircraft inputs of a flight disappear together
            gone = torch.from_numpy(self.rng.random(len(index)) < self.hide)
            x = out[1]
            x[gone.nonzero(), torch.tensor(self.aircraft)] = float("nan")
            if len(out) > 2:
                out[2][gone] = 0
        return out


def train_model(data, train, epochs, batch, seed, label):
    data.training = True
    model, seconds = ff.fit(data, train, SETTING, epochs, batch, seed, label)
    data.training = False
    return model, seconds


def search():
    path = FOLDER / "transformer_search.json"
    trials = json.loads(path.read_text()) if path.exists() else []
    for label, new, hide, seed in (("current inputs", False, 0., 42), ("new inputs", True, 0., 42), ("new inputs, 10% hidden", True, .1, 42), ("current inputs", False, 0., 43), ("new inputs", True, 0., 43), ("new inputs, 10% hidden", True, .1, 43)):
        if any(t["label"] == label and t["seed"] == seed for t in trials):
            continue
        data, rng = RicherSource(new=new, hide=hide), np.random.default_rng(1)
        train = rng.choice(np.flatnonzero((data.month <= 6) & (data.day <= 181 - LAG) & data.usable), 500_000, replace=False)
        july = np.sort(rng.choice(np.flatnonzero(data.month == 7), 150_000, replace=False))
        model, seconds = train_model(data, train, 1, 1024, seed, "search")
        s, y, gone = ff.score(model, data, july)[:, 0], data.y[july], ~data.usable[july] | np.isnan(data.live[july, 0])
        trials.append(dict(label=label, seed=seed, july_ap=float(average_precision_score(y, s)), july_ap_no_aircraft=float(average_precision_score(y[gone], s[gone])), seconds=seconds, parameters=sum(p.numel() for p in model.parameters())))
        print(trials[-1], flush=True)
        path.write_text(json.dumps(trials, indent=2))
    print("SEARCH DONE", flush=True)


def train():
    """Two models trained the same way: current inputs and new inputs, both without the broken-link flights."""
    for name, new in (("current", False), ("new", True)):
        if len(sys.argv) > 2 and name != sys.argv[2] or (WORK / f"richer_{name}.pt").exists():
            continue
        data = RicherSource(new=new, hide=json.loads((FOLDER / "choice.json").read_text())["hide"] if new else 0.)
        index = np.flatnonzero((data.day <= OCTOBER_FIRST - LAG) & data.usable)
        model, seconds = train_model(data, index, 2, 2048, 42, name)
        later = np.flatnonzero(data.month >= 10)
        s = ff.score(model, data, later)[:, 0].astype(np.float64)
        np.savez(WORK / f"richer_{name}_scores.npz", row=later, score=s, seconds=seconds, low=data.low, high=data.high, mean=data.mean, std=data.std)
        torch.save(model.state_dict(), WORK / f"richer_{name}.pt")
        k = data.month[later] == 10
        print(name, "October AP", average_precision_score(data.y[later][k], s[k]), f"{seconds:.0f}s", flush=True)
    print("TRAIN DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    dict(search=search, train=train)[sys.argv[1]]()
