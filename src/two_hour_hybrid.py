"""Two-hour-ahead FlightFormer-GA: data preparation and the TabTransformer.

    python -m src.two_hour_hybrid prepare
    python -m src.two_hour_hybrid transformer
    python -m src.two_hour_compare            # hybrid, GA and random controls

The day-ahead experiments are unchanged. This is an additional research question.
Periods: Transformer January-June, classifiers July-September, decisions October,
one final November-December scoring. November-December was examined in earlier work,
so results are exploratory.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from src import shorthorizon
from src.data.policy import RAW_SHA256
from src.features.pipeline import CATEGORIES
from src.features.schedule import digest
from src.improve import CALENDAR, LAG, MANIFEST, add_month_cycle, history_features

# src.clean_aircraft points these at corrected copies.
WORK = Path(os.environ.get("TWO_HOUR_WORK", "data/two_hour"))
OUT = Path(os.environ.get("TWO_HOUR_OUT", "results/two_hour"))
# MONTH is left out: July-December values are never seen in January-June.
TOKENS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "ROUTE", "FLIGHT_NUMBER",
          "DAY_OF_WEEK", "DEP_HOUR", "PART_OF_DAY",
          "INBOUND_STATUS", "INBOUND_DELAY_BAND", "TURNAROUND_BAND",
          "AIRPORT_LATE_BAND", "CARRIER_LATE_BAND"]
JUNE_HOLDOUT = 175  # 24 June, as in the day-ahead Transformer
DIM = 16


def bands(name, cuts, alias):
    """0 is reserved for missing, so an unknown state is its own token."""
    expr = pl.lit(1)
    for cut in cuts:
        expr = expr + (pl.col(name) > cut).cast(pl.Int32)
    return pl.when(pl.col(name).is_null() | pl.col(name).is_nan()).then(0).otherwise(expr).alias(alias)


def two_hour_tokens(frame):
    delay = pl.coalesce("INBOUND_ARR_DELAY", "INBOUND_DEP_DELAY", "INBOUND_OVERDUE")
    status = (pl.when(pl.col("TURNAROUND").is_null()).then(0)
              .when(pl.col("INBOUND_ARR_DELAY").is_not_null()).then(1)
              .when(pl.col("INBOUND_DEP_DELAY").is_not_null()).then(2)
              .when(pl.col("INBOUND_OVERDUE").is_not_null()).then(3).otherwise(4))
    return frame.with_columns(status.alias("INBOUND_STATUS"), delay.alias("_DELAY")).with_columns(
        bands("_DELAY", [-10, 0, 10, 20, 30, 45, 60, 90, 120, 180], "INBOUND_DELAY_BAND"),
        bands("TURNAROUND", [25, 35, 45, 60, 80, 120, 240], "TURNAROUND_BAND"),
        bands("ORIGIN_RATE_3H", [0, .05, .1, .15, .2, .3, .4, .6], "AIRPORT_LATE_BAND"),
        bands("CARRIER_RATE_3H", [0, .05, .1, .15, .2, .3, .4, .6], "CARRIER_LATE_BAND")).drop("_DELAY")


def prepare(args):
    WORK.mkdir(parents=True, exist_ok=True)
    if digest(args.features) != json.loads(MANIFEST.read_text())["sha256"] or digest(args.raw) != RAW_SHA256:
        raise ValueError("Unexpected input files")
    raw = pl.read_csv(args.raw, columns=shorthorizon.RAW_COLUMNS, schema_overrides={
        "ORIGIN_AIRPORT": pl.String, "DESTINATION_AIRPORT": pl.String})
    late = shorthorizon.features(raw, 2)
    del raw
    frame = add_month_cycle(pl.read_parquet(args.features))
    history = history_features(frame)
    extra = history.columns + [c for c in late.columns if c != "FLIGHT_ID"]
    frame = pl.concat([frame, history], how="horizontal").join(
        late, on="FLIGHT_ID", how="left", maintain_order="left", validate="1:1")
    del late, history
    frame = two_hour_tokens(frame)
    month = frame["MONTH"].to_numpy()
    names = CALENDAR + extra
    x = np.lib.format.open_memmap(WORK / "tabular.npy", mode="w+", dtype=np.float32,
                                  shape=(frame.height, len(names)))
    for i, name in enumerate(names):
        column = frame[name]
        if name in CATEGORIES:  # codes from January-September
            known = column.filter(pl.Series(month <= 9)).unique().sort().to_list()
            column = column.replace_strict({v: j for j, v in enumerate(known, 1)}, default=0,
                                           return_dtype=pl.Int32)
        x[:, i] = column.cast(pl.Float32).fill_null(np.nan).to_numpy()
    x.flush()
    tokens = np.empty((frame.height, len(TOKENS)), dtype=np.int16)
    sizes = []
    for i, name in enumerate(TOKENS):  # codes from January-June, at least 20 flights
        counts = frame[name].filter(pl.Series(month <= 6)).value_counts().filter(pl.col("count") >= 20)
        known = counts[name].sort().to_list()
        tokens[:, i] = frame[name].replace_strict({v: j for j, v in enumerate(known, 1)}, default=0,
                                                  return_dtype=pl.Int32).to_numpy()
        sizes.append(len(known) + 1)
    np.save(WORK / "tokens.npy", tokens)
    np.savez(WORK / "meta.npz", y=frame["IS_DELAYED"].to_numpy(), month=month,
             day=frame["DAY_OF_YEAR"].to_numpy(), id=frame["FLIGHT_ID"].to_numpy())
    (WORK / "schema.json").write_text(json.dumps(dict(columns=names, tokens=TOKENS, sizes=sizes)))
    print("prepared", x.shape, sizes)


def numeric_inputs(x, fit, columns):
    """Standardize on the training rows; a missing value becomes 0 plus a flag."""
    keep = [i for i, c in enumerate(columns) if c not in CATEGORIES]
    part = np.array(x[:, keep], dtype=np.float32)
    top = np.nanpercentile(part[fit][::20], 99.5, axis=0).astype(np.float32)
    np.minimum(part, top, out=part)
    mean, std = np.nanmean(part[fit], axis=0, dtype=np.float64), np.nanstd(part[fit], axis=0, dtype=np.float64)
    part -= mean.astype(np.float32)
    part /= np.maximum(std, 1e-6).astype(np.float32)
    gaps = np.isnan(part)
    flagged = [j for j in range(len(keep)) if gaps[fit][:, j].mean() > .001]
    flags = gaps[:, flagged].astype(np.float32)
    part[gaps] = 0
    return np.concatenate([part, flags], axis=1)


def transformer(args):
    import torch
    from torch import nn
    from src.models.tabtransformer import Block

    class Model(nn.Module):
        """Same layout as src.models.tabtransformer, with the two-hour tokens added."""

        def __init__(self, sizes, numeric):
            super().__init__()
            self.register_buffer("offset", torch.tensor(np.r_[0, np.cumsum(sizes[:-1])]))
            self.tokens = nn.Embedding(sum(sizes), DIM)
            self.columns = nn.Parameter(torch.randn(len(sizes), DIM) * .02)
            self.blocks = nn.Sequential(*(Block(DIM, 4, .1) for _ in range(2)))
            self.head = nn.Sequential(nn.Linear(DIM * len(sizes) + numeric, 64), nn.GELU(),
                                      nn.Dropout(.1), nn.Linear(64, 1))

        def contextual(self, c):
            return self.blocks(self.tokens(c + self.offset) + self.columns).flatten(1)

        def forward(self, c, n):
            return self.head(torch.cat((self.contextual(c), n), 1)).flatten()

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    schema = json.loads((WORK / "schema.json").read_text())
    meta = np.load(WORK / "meta.npz")
    day, y = meta["day"], meta["y"].astype(np.float32)
    fit = day <= JUNE_HOLDOUT - LAG
    check = (day >= JUNE_HOLDOUT) & (meta["month"] == 6)
    nums = torch.from_numpy(numeric_inputs(np.load(WORK / "tabular.npy", mmap_mode="r"), fit, schema["columns"]))
    cats = torch.from_numpy(np.load(WORK / "tokens.npy").astype(np.int32))
    model = Model(schema["sizes"], nums.shape[1])
    rows = torch.from_numpy(np.flatnonzero(fit))
    labels = torch.from_numpy(y)
    ratio = float((1 - y[fit]).sum() / y[fit].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    @torch.inference_mode()
    def score(index, keep=False):
        model.eval()
        p = np.empty(len(index), dtype=np.float32)
        z = np.empty((len(index), DIM * len(TOKENS)), dtype=np.float16) if keep else None
        for i in range(0, len(index), 8192):
            ix = torch.from_numpy(index[i:i + 8192])
            features = model.contextual(cats[ix])
            p[i:i + 8192] = model.head(torch.cat((features, nums[ix]), 1)).sigmoid().flatten().numpy()
            if keep:
                z[i:i + 8192] = features.numpy()
        return p, z

    held, best, stale, log, started = np.flatnonzero(check), -1, 0, [], perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        ts = perf_counter()
        for step, ix in enumerate(rows[torch.randperm(len(rows))].split(1024)):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(cats[ix], nums[ix]), labels[ix])
            loss.backward()
            optimizer.step()
            if args.steps and step >= args.steps:
                break
        ap = float(average_precision_score(y[held], score(held)[0]))
        log.append(dict(epoch=epoch, june_ap=ap, seconds=perf_counter() - ts))
        print(log[-1], flush=True)
        if ap > best:
            best, stale = ap, 0
            torch.save(model.state_dict(), WORK / "transformer.pt")
        else:
            stale += 1
            if stale >= 2:
                break
    model.load_state_dict(torch.load(WORK / "transformer.pt", weights_only=True))
    later = np.flatnonzero(meta["month"] >= 7)
    p, z = score(later, keep=True)
    np.savez(WORK / "embeddings.npz", id=meta["id"][later], p=p, z=z)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transformer.json").write_text(json.dumps(dict(
        training_rows=len(rows), june_ap=best, epochs=log, training_seconds=perf_counter() - started,
        parameters=sum(v.numel() for v in model.parameters()), tokens=TOKENS, class_weight=ratio), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "transformer"])
    parser.add_argument("--features", default="data/processed/features_v1.parquet")
    parser.add_argument("--raw", default="data/raw/flights.csv")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=0, help="limit steps per epoch (testing only)")
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else transformer)(args)


if __name__ == "__main__":
    main()
