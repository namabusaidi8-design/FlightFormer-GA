"""Second TabTransformer: attention over categories and live delay information.

Differences from src.two_hour_hybrid: numeric inputs become eight group tokens, so attention
can combine, say, the inbound aircraft with the airport's state; and it learns four targets
(15, 30 and 60 minute delays, and delay length).

Its outputs are chronological and out of fold: each period is scored by a model trained only
on earlier months. January-March has no earlier model, so its outputs are missing there.
    January-March  -> April-June
    January-June   -> July-September
    January-September -> October-December

    python -m src.flightformer2 search      # January-June fit, July score, small samples
    python -m src.flightformer2 train
"""
import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from src.features.pipeline import CATEGORIES
from src.improve import LAG, OCTOBER_FIRST
from src.models.tabtransformer import Block
from src.two_hour_hybrid import OUT, WORK

CATS = 8  # the first eight tokens are ordinary categories, the rest were delay bands
FOLDS = ((3, (4, 5, 6), 3), (6, (7, 8, 9), 2), (9, (10, 11, 12), 2))  # last fit month, scored months, epochs
BASE = dict(dim=32, layers=3, heads=4, dropout=.1, lr=2e-3, ft=False, temporal=False)
# FT-Transformer style: the strongest numeric inputs each get a token of their own.
SINGLE = ["CHAIN_CARRIED_DELAY", "CHAIN_LAST_DELAY", "CHAIN_SLACK", "TURNAROUND", "INBOUND_ARR_DELAY", "INBOUND_DEP_DELAY",
          "INBOUND_OVERDUE", "ORIGIN_DEP_MEAN_60", "ORIGIN_OVERDUE_SHARE", "CARRIER_MEAN_3H", "DEST_DEP_MEAN_60",
          "SYSTEM_DEP_LATE_60", "FLIGHT_RATE_28D", "ORIGIN_HOUR_RATE_28D", "SCHEDULED_DEPARTURE", "SCHEDULED_TIME"]
OUTPUTS = ["T_LATE15", "T_LATE30", "T_LATE60", "T_MINUTES"]


def group_of(name):
    if name.startswith(("CHAIN", "INBOUND", "TURNAROUND")):
        return "aircraft"
    if name.startswith("ORIGIN") and name.endswith(("_60", "_360", "_120", "_90", "OVERDUE", "SHARE", "_3H")):
        return "origin_now"
    if name.startswith("DEST_") and not name.startswith("DEST_HOUR"):
        return "destination_now"
    if name.startswith(("SYSTEM", "AIRLINE_ALL", "CARRIER_ORIGIN_OVERDUE")) or name.endswith("_3H"):
        return "network_now"
    if name.startswith(("ORIGIN_", "ALL_")):
        return "origin_history"
    if name.startswith(("DESTINATION_", "DEST_HOUR", "ROUTE_")):
        return "destination_history"
    if name.startswith(("AIRLINE_", "CARRIER_", "FLIGHT_")):
        return "airline_history"
    return "schedule"


class FlightFormer(nn.Module):
    def __init__(self, sizes, groups, dim=32, layers=3, heads=4, dropout=.1, temporal=False, sequences=((4, 8), (4, 3))):
        super().__init__()
        self.register_buffer("offset", torch.tensor(np.r_[0, np.cumsum(sizes[:-1])]))
        self.tokens = nn.Embedding(sum(sizes), dim)
        self.groups = [torch.tensor(g) for g in groups]
        self.project = nn.ModuleList(nn.Sequential(nn.Linear(3 * len(g), 64), nn.GELU(), nn.Linear(64, dim)) for g in groups)
        # Temporal attention: one token per earlier leg and per recent airport hour, with its position.
        self.temporal = temporal
        if temporal:
            self.leg = nn.Sequential(nn.Linear(sequences[0][1], 64), nn.GELU(), nn.Linear(64, dim))
            if len(sequences) > 1:
                self.hour = nn.Sequential(nn.Linear(sequences[1][1], 64), nn.GELU(), nn.Linear(64, dim))
        count = len(sizes) + len(groups) + (sum(n for n, _ in sequences) if temporal else 0)
        self.place = nn.Parameter(torch.randn(count, dim) * .02)
        self.blocks = nn.Sequential(*(Block(dim, heads, dropout) for _ in range(layers)))
        self.head = nn.Sequential(nn.Linear(dim * count, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 4))

    def forward(self, c, x, legs=None, hours=None):
        return self.head[2:](self.embed(c, x, legs, hours))

    def embed(self, c, x, legs=None, hours=None):
        """The 128 values of the last hidden layer, before the outputs."""
        gap = torch.isnan(x)
        x = torch.where(gap, 0., x)
        log = torch.sign(x) * torch.log1p(3 * x.abs())
        parts = [p(torch.cat((x[:, g], log[:, g], gap[:, g].float()), 1)) for g, p in zip(self.groups, self.project)]
        t = [self.tokens(c + self.offset), torch.stack(parts, 1)]
        if self.temporal:
            t += [self.leg(legs)] + ([self.hour(hours)] if hours is not None else [])
        return self.head[:2](self.blocks(torch.cat(t, 1) + self.place).flatten(1))


class Source:
    def __init__(self, raw):
        meta = np.load(WORK / "meta.npz")
        self.month, self.day, self.y = meta["month"], meta["day"], meta["y"]
        self.usable = ~meta["suspect"] if "suspect" in meta else np.ones(len(self.y), bool)
        schema = json.loads((WORK / "schema.json").read_text())
        live = (WORK / "live.txt").read_text().split("\n")
        self.table, self.live = (np.load(WORK / f, mmap_mode="r") for f in ("tabular.npy", "live.npy"))
        self.keep = [i for i, c in enumerate(schema["columns"]) if c not in CATEGORIES]
        self.names = [schema["columns"][i] for i in self.keep] + live
        self.sizes = schema["sizes"][:CATS]
        self.cats = np.load(WORK / "tokens.npy", mmap_mode="r")
        self.temporal = False
        self.sequences = [np.load(WORK / f, mmap_mode="r") for f in ("legs.npy", "hours.npy") if (WORK / f).exists()]
        minutes = pl.read_csv(raw, columns=["DEPARTURE_DELAY"])["DEPARTURE_DELAY"].gather(meta["id"]).to_numpy().astype(np.float32)
        assert np.array_equal(minutes >= 15, self.y == 1)
        self.target = np.column_stack([minutes >= 15, minutes >= 30, minutes >= 60,
                                       np.arcsinh(np.clip(minutes, -20, 300) / 15)]).astype(np.float32)
        kinds = [group_of(n) for n in self.names]
        self.groups = [[i for i, k in enumerate(kinds) if k == g] for g in sorted(set(kinds))]
        self.group_names = {g: [n for n, k in zip(self.names, kinds) if k == g] for g in sorted(set(kinds))}

    def values(self, index):
        return np.concatenate([self.table[index][:, self.keep], self.live[index]], axis=1)

    def scale(self, index):
        part = self.values(np.sort(np.random.default_rng(0).choice(index, 200_000, replace=False)))
        self.low, self.high = np.nanpercentile(part, [.5, 99.5], axis=0).astype(np.float32)
        part = np.clip(part, self.low, self.high)
        self.mean, self.std = np.nanmean(part, axis=0), np.maximum(np.nanstd(part, axis=0), 1e-6)

    def batch(self, index):
        x = (np.clip(self.values(index), self.low, self.high) - self.mean) / self.std
        base = (torch.from_numpy(np.asarray(self.cats[index][:, :CATS], dtype=np.int64)), torch.from_numpy(x.astype(np.float32)))
        return base + tuple(torch.from_numpy(q[index].astype(np.float32)) for q in self.sequences) if self.temporal else base


def make_model(data, setting):
    groups = list(data.groups)
    if setting["ft"]:
        single = [data.names.index(n) for n in getattr(data, "single", SINGLE)]
        groups = [[i for i in g if i not in single] for g in groups] + [[i] for i in single]
        groups = [g for g in groups if g]
    return FlightFormer(data.sizes, groups, setting["dim"], setting["layers"], setting["heads"], setting["dropout"], setting["temporal"],
                        getattr(data, "shape", ((4, 8), (4, 3))))


def fit(data, train, setting, epochs, batch, seed, label, limit=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data.scale(train)
    data.temporal = setting["temporal"]
    model = make_model(data, setting)
    steps = min(epochs * (len(train) // batch), limit or 10**9)
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting["lr"], weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, setting["lr"], total_steps=steps + 1, pct_start=.1)
    started, step = perf_counter(), 0
    model.train()
    while step < steps:
        order = rng.permutation(train)
        for i in range(0, len(order) - batch + 1, batch):
            index = np.sort(order[i:i + batch])
            goal = torch.from_numpy(data.target[index])
            out = model(*data.batch(index))
            loss = F.binary_cross_entropy_with_logits(out[:, :3], goal[:, :3]) + .3 * F.smooth_l1_loss(out[:, 3], goal[:, 3])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            step += 1
            if step % 500 == 0:
                print(f"{label} step {step}/{steps} loss {loss.item():.4f} {perf_counter() - started:.0f}s", flush=True)
            if step >= steps:
                break
    return model.eval(), perf_counter() - started


@torch.inference_mode()
def score(model, data, index):
    return np.concatenate([model(*data.batch(index[i:i + 8192])).numpy() for i in range(0, len(index), 8192)])


def search(data):
    """One change at a time from the best so far, on a 500,000-flight sample."""
    rng = np.random.default_rng(1)
    train = rng.choice(np.flatnonzero((data.month <= 6) & (data.day <= 181 - LAG)), 500_000, replace=False)
    july = np.sort(rng.choice(np.flatnonzero(data.month == 7), 150_000, replace=False))
    path = OUT / "flightformer2_search.json"
    known = json.loads(path.read_text())["trials"] if path.exists() else []
    trials = []

    def attempt(setting):
        for old in known:
            old.setdefault("temporal", False)
            if all(old[k] == v for k, v in setting.items()):
                trials.append(old)
                return old["july_ap"]
        model, seconds = fit(data, train, setting, 1, 1024, 42, "search")
        ap = float(average_precision_score(data.y[july], score(model, data, july)[:, 0]))
        trials.append(dict(setting, july_ap=ap, seconds=seconds, parameters=sum(p.numel() for p in model.parameters())))
        print(trials[-1], flush=True)
        return ap

    best, best_ap = dict(BASE), attempt(BASE)
    for name, values in (("ft", (True,)), ("lr", (1e-3, 4e-3)), ("dropout", (0., .2)), ("layers", (2, 4)),
                         ("heads", (8,)), ("dim", (64,)), ("temporal", (True,))):
        for value in values:
            setting = dict(best, **{name: value})
            ap = attempt(setting)
            if ap > best_ap + .0005:  # ignore differences too small to matter
                best_ap, chosen = ap, setting
            else:
                chosen = best
            best = chosen
    path.write_text(json.dumps(dict(best=best, trials=trials), indent=2))
    print("best", best, best_ap, flush=True)


def train_all(data, args):
    chosen = OUT / "flightformer2_search.json"
    setting = json.loads(chosen.read_text())["best"] if chosen.exists() else BASE
    tag = ""
    if args.no_temporal:
        setting, tag = dict(setting, temporal=False), "_no_temporal"
    result = np.full((len(data.y), 4), np.nan, dtype=np.float32)
    log = []
    ends = {3: 90, 6: 181, 9: OCTOBER_FIRST - 1}
    for fold, (last, scored, epochs) in enumerate(FOLDS):
        train = np.flatnonzero((data.day <= ends[last] - LAG + 1) & data.usable)
        model, seconds = fit(data, train, setting, epochs, args.batch, 42, f"fold {fold}")
        index = np.flatnonzero(np.isin(data.month, scored))
        result[index] = score(model, data, index)
        torch.save(model.state_dict(), WORK / f"flightformer2{tag}_{fold}.pt")
        check = index[data.month[index] == 10] if last == 9 else index
        rows = np.searchsorted(index, check)
        log.append(dict(trained_to_month=last, scored_months=scored, rows=len(train), epochs=epochs, seconds=seconds,
                        ap=float(average_precision_score(data.y[check], result[index][rows, 0])),
                        ap_months="October" if last == 9 else "all scored"))
        print(log[-1], flush=True)
    np.save(WORK / f"ff2{tag}.npy", result)
    (OUT / f"flightformer2{tag}.json").write_text(json.dumps(dict(
        setting=setting, folds=log, parameters=sum(p.numel() for p in model.parameters()), outputs=OUTPUTS,
        groups=data.group_names), indent=2))


def apply_saved(data, args):
    """Rebuild the out-of-fold outputs from published weights, without training."""
    tag = "_no_temporal" if args.no_temporal else ""
    setting = json.loads((OUT / f"flightformer2{tag}.json").read_text())["setting"]
    result, ends = np.full((len(data.y), 4), np.nan, dtype=np.float32), {3: 90, 6: 181, 9: OCTOBER_FIRST - 1}
    data.temporal = setting["temporal"]
    for fold, (last, scored, _) in enumerate(FOLDS):
        data.scale(np.flatnonzero((data.day <= ends[last] - LAG + 1) & data.usable))
        model = make_model(data, setting)
        model.load_state_dict(torch.load(WORK / f"flightformer2{tag}_{fold}.pt", weights_only=True))
        index = np.flatnonzero(np.isin(data.month, scored))
        result[index] = score(model.eval(), data, index)
        print(f"scored months {scored} with saved fold {fold}", flush=True)
    np.save(WORK / f"ff2{tag}.npy", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["search", "train", "apply"])
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-temporal", action="store_true", help="ablation: same model without the sequence tokens")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = Source(args.raw)
    if args.stage == "search":
        search(data)
    else:
        (train_all if args.stage == "train" else apply_saved)(data, args)


if __name__ == "__main__":
    main()
