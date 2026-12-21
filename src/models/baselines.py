"""CPU baselines using identical schedule and history predictors."""
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

from src.features.pipeline import CATEGORIES, FEATURES, validate
from src.features.sanity import Encoder

K = len(CATEGORIES)


class Batches(xgb.DataIter):
    def __init__(self, x, y, size):
        self.x, self.y, self.size = x, y, size
        self.reset()
        super().__init__()

    def reset(self):
        self.pos = 0

    def next(self, input_data):
        if self.pos >= len(self.y):
            return False
        part = slice(self.pos, self.pos + self.size)
        self.pos += self.size
        input_data(data=self.x[part], label=self.y[part])
        return True


def fit_encoder(frames):
    # Aggregate only training categories and observed durations.
    vocab = {c: set() for c in CATEGORIES}
    durations = []
    for frame in frames():
        validate(frame.select(FEATURES).columns)
        for c in CATEGORIES:
            vocab[c].update(frame[c].unique().to_list())
        durations.append(frame["SCHEDULED_TIME"].drop_nulls())
    encoder = Encoder()
    encoder.vocab = {c: {v: i for i, v in enumerate(sorted(values), 1)}
                     for c, values in vocab.items()}
    encoder.duration = pl.concat(durations).median()
    return encoder


def encode(frames, encoder, path, n):
    x = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(n, len(FEATURES)))
    y = np.empty(n, dtype=np.int32)
    offset = 0
    for f in frames():
        end = offset + f.height
        x[offset:end] = encoder.transform(f.select(FEATURES))
        y[offset:end] = f["IS_DELAYED"].to_numpy()
        offset = end
    if offset != n:
        raise ValueError("Training count mismatch")
    x.flush()
    return x, y


class Baseline:
    def __init__(self, name, encoder):
        self.name = name
        self.encoder = encoder

    def design(self, x):
        return sparse.hstack((self.onehot.transform(x[:, :K]),
                              self.scaler.transform(x[:, K:])), format="csr", dtype=np.float32)

    def fit(self, x, y, params, cfg):
        seed, jobs, batch = cfg["seed"], cfg["threads"], cfg["batch"]
        counts = np.bincount(y, minlength=2)
        self.ratio = float(counts[0] / counts[1])
        if self.name == "logistic":
            self.scaler = StandardScaler()
            for i in range(0, len(y), batch):
                self.scaler.partial_fit(x[i:i+batch, K:])
            cats = [np.arange(len(self.encoder.vocab[c])+1, dtype=np.float32) for c in CATEGORIES]
            self.onehot = OneHotEncoder(categories=cats, handle_unknown="ignore", dtype=np.float32)
            self.onehot.fit(x[:1, :K])
            self.model = SGDClassifier(loss="log_loss", random_state=seed, learning_rate="constant",
                                       eta0=0.003, average=True, **params)
            weights = len(y) / (2 * counts)
            rng = np.random.default_rng(seed)
            for _ in range(cfg["logistic_epochs"]):
                order = rng.permutation(len(y))
                for i in range(0, len(y), batch):
                    idx = order[i:i+batch]
                    self.model.partial_fit(self.design(x[idx]), y[idx], classes=np.array([0, 1]),
                                           sample_weight=weights[y[idx]].astype(np.float32))
        elif self.name == "forest":
            self.model = RandomForestClassifier(class_weight="balanced", n_jobs=jobs,
                                                random_state=seed, **params).fit(x, y)
        elif self.name == "xgboost":
            options = dict(params)
            rounds = options.pop("rounds")
            matrix = xgb.QuantileDMatrix(Batches(x, y, batch), nthread=jobs)
            self.model = xgb.train(dict(options, objective="binary:logistic", seed=seed,
                                        nthread=jobs, scale_pos_weight=self.ratio), matrix,
                                   num_boost_round=rounds)
        else:
            raise ValueError(self.name)
        return self

    def predict(self, frame, config):
        parts = []
        for chunk in frame.iter_slices(config["batch"]):
            x = self.encoder.transform(chunk.select(FEATURES))
            if self.name == "xgboost":
                p = self.model.inplace_predict(x)
            else:
                p = self.model.predict_proba(self.design(x) if self.name == "logistic" else x)[:, 1]
            parts.append(p)
        return np.concatenate(parts)
