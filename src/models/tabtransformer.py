"""FlightFormer tabular encoder based on Huang et al., arXiv:2012.06678."""
from collections import Counter

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from src.features.pipeline import NUMERIC

CATS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "ROUTE",
        "FLIGHT_NUMBER", "MONTH", "DAY_OF_WEEK", "DEP_HOUR", "PART_OF_DAY"]
# The ordinal day of year would extrapolate outside its Jan-June training range.
NUMS = [c for c in NUMERIC if c != "DAY_OF_YEAR"]


def fit_preprocessor(frames, minimum):
    counts = {c: Counter() for c in CATS}
    durations = []
    for frame in frames():
        for c in CATS:
            counts[c].update(dict(frame.group_by(c).len().iter_rows()))
        durations.append(frame["SCHEDULED_TIME"].drop_nulls())
    vocab = {c: {v: i for i, v in enumerate(sorted(k for k, n in freq.items()
                                                  if n >= minimum), 1)}
             for c, freq in counts.items()}
    median = pl.concat(durations).median()
    return dict(vocab=vocab, median=median, cats=CATS, nums=NUMS)


def encode(frame, state):
    cats = frame.select([pl.col(c).replace_strict(state["vocab"][c], default=0,
                         return_dtype=pl.Int32) if state["vocab"][c] else
                         pl.col(c).is_null().cast(pl.Int32)*0 for c in CATS])
    nums = frame.select(NUMS).with_columns(pl.col("SCHEDULED_TIME").fill_null(state["median"]))
    x = np.array(nums.to_numpy(), dtype=np.float32, order="C", copy=True)
    if "mean" in state:
        x -= np.asarray(state["mean"], dtype=np.float32)
        x /= np.asarray(state["scale"], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid numeric features")
    return torch.from_numpy(cats.to_numpy(order="c").copy()), torch.from_numpy(x)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim*3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = self.norm1(x + self.drop(self.proj(out)))
        return self.norm2(x + self.drop(self.ff(x)))


class TabTransformer(nn.Module):
    def __init__(self, state, dim, heads, layers, dropout):
        super().__init__()
        sizes = [len(state["vocab"][c])+1 for c in CATS]
        self.register_buffer("offset", torch.tensor([0]+np.cumsum(sizes[:-1]).tolist()))
        self.tokens = nn.Embedding(sum(sizes), dim)
        self.columns = nn.Parameter(torch.randn(len(sizes), dim)*0.02)
        self.blocks = nn.Sequential(*(Block(dim, heads, dropout) for _ in range(layers)))
        self.head = nn.Sequential(nn.Linear(dim*len(sizes)+len(NUMS), 64),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def contextual(self, categories):
        return self.blocks(self.tokens(categories + self.offset) + self.columns).flatten(1)

    def forward(self, categories, numeric):
        return self.head(torch.cat((self.contextual(categories), numeric), 1)).flatten()
