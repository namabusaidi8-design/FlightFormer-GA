"""One entry point for the four ways of joining the FT-Transformer and XGBoost.

    python -m src.fusion_modes --fusion fixed        50-50 average in log-odds (FlightFormer-Fusion, the published model)
    python -m src.fusion_modes --fusion optimised    one weight for all flights, chosen on October
    python -m src.fusion_modes --fusion adaptive     a small network picks the weight for each flight (mixture of experts)
    python -m src.fusion_modes --fusion feature      the Transformer's last hidden layer becomes extra XGBoost inputs
    python -m src.fusion_modes --fusion compare      table of all four, with significance tests

Settings are in configs/fusion_modes.json. Without --fusion, its "fusion" entry decides. Set TWO_HOUR_WORK and TWO_HOUR_OUT to the
corrected folders. The two experts are the published ones and are not changed. Each hybrid keeps its model and settings in
its own folder, models/hybrids/<fusion>. Choices use October 2015; January-March 2016 numbers are exploratory.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from torch import nn

from src import flightformer2 as ff
from src import fusion_study as study
from src import roadmap
from src.improve import LAG, OCTOBER_FIRST
from src.sequence_control import SequenceData
from src.two_hour_compare import MISSING, OUT, WORK, boost, predict
from src.two_hour_final import Settings, logit

KINDS, MODELS = ("fixed", "optimised", "adaptive", "feature"), Path("models/hybrids")
SETS, HIDDEN = study.SETS, 128
ENCODERS = {1: 181, 2: OCTOBER_FIRST - 1}  # saved Transformer fold: last day of its training period


def save(kind, settings, scores):
    folder = MODELS / kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(dict(fusion=kind, **settings), indent=2))
    np.savez(WORK / f"scores_hybrid_{kind}.npz", **scores)


# ---- prediction level -------------------------------------------------------------------------
def fixed(world, x, t, config):
    save("fixed", config, study.blend(x, t, config["transformer_share"]))


def optimised(world, x, t, config):
    grid = np.arange(0, 1 + 1e-9, config["step"])
    ap = [float(average_precision_score(world.y["october"], study.blend(x, t, w)["october"])) for w in grid]
    w = float(grid[int(np.argmax(ap))])
    save("optimised", dict(config, transformer_share=w, october_ap=dict(zip(map(lambda v: f"{v:.2f}", grid), ap))), study.blend(x, t, w))


def network(inputs, layers, units, dropout):
    parts, width = [], inputs
    for _ in range(layers):
        parts += [nn.Linear(width, units), nn.ReLU(), nn.Dropout(dropout)]
        width = units
    last = nn.Linear(width, 1)
    nn.init.zeros_(last.weight), nn.init.zeros_(last.bias)  # sigmoid(0) = 0.5: both experts start equal
    return nn.Sequential(*parts, last, nn.Sigmoid())


def share(net, z):
    """The Transformer's weight for each flight."""
    with torch.no_grad():
        return net.eval()(torch.from_numpy(z))[:, 0].numpy().astype(np.float64)


def train_gate(z, x, t, y, day, layers, units, dropout, config):
    """Fitted on July to early September, stopped early on the rest of September, with a gap between them."""
    torch.manual_seed(42)
    fit, held = np.flatnonzero(day < 249 - LAG), torch.from_numpy(np.flatnonzero(day >= 249))
    net = network(z.shape[1], layers, units, dropout)
    Z, X, T, Y = (torch.from_numpy(np.asarray(v, dtype=np.float32)) for v in (z, x, t, y))
    optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    def loss_of(ix):
        w = net(Z[ix])[:, 0]
        return nn.functional.binary_cross_entropy_with_logits(w * T[ix] + (1 - w) * X[ix], Y[ix])
    best, state, stale, rng = np.inf, None, 0, np.random.default_rng(42)
    for epoch in range(config["max_epochs"]):
        net.train()
        order = torch.from_numpy(rng.permutation(fit))
        for i in range(0, len(order), config["batch"]):
            optimizer.zero_grad()
            loss_of(order[i:i + config["batch"]]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            now = float(loss_of(held))
        if now < best - 1e-6:
            best, state, stale = now, {k: v.clone() for k, v in net.state_dict().items()}, 0
        elif (stale := stale + 1) == config["patience"]:
            break
    net.load_state_dict(state)
    return net, best, epoch + 1


def gate_inputs(world):
    return np.array([world.data.columns.index(c) for c in roadmap.SAFE])


def adaptive(world, x, t, config):
    """Gate inputs never depend on which aircraft was recorded."""
    summer, sx, st, sy, sday = roadmap.out_of_fold(world)
    cols = gate_inputs(world)
    z, scale = roadmap.context(world.data.rows(summer, cols), sx, st)
    seen = {p: roadmap.context(world.rows(p, cols), x[p], t[p], scale)[0] for p in SETS}
    trials, nets = [], []
    for layers in config["layers"]:
        for units in config["units"]:
            for dropout in config["dropout"]:
                net, loss, epochs = train_gate(z, sx, st, sy, sday, layers, units, dropout, config)
                w = share(net, seen["october"])
                trials.append(dict(layers=layers, units=units, dropout=dropout, parameters=sum(p.numel() for p in net.parameters()), epochs=epochs, september_log_loss=loss,
                                   october_ap=float(average_precision_score(world.y["october"], w * t["october"] + (1 - w) * x["october"])),
                                   transformer_share_5_50_95=[float(v) for v in np.percentile(w, [5, 50, 95])], saturated=float(((w < .05) | (w > .95)).mean())))
                nets.append(net)
                print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in trials[-1].items()}, flush=True)
    top = max(r["october_ap"] for r in trials)
    close = [i for i, r in enumerate(trials) if r["october_ap"] >= top - config["tolerance_ap"]]
    i = min(close, key=lambda i: (trials[i]["parameters"], -trials[i]["october_ap"]))  # simplest among the best
    chosen, scores, use = trials[i], {}, {}
    for p in SETS:
        w = share(nets[i], seen[p])
        scores[p] = w * t[p] + (1 - w) * x[p]
        use[p] = dict(transformer_share_5_50_95=[float(v) for v in np.percentile(w, [5, 50, 95])], saturated=float(((w < .05) | (w > .95)).mean()))
    save("adaptive", dict(chosen={k: chosen[k] for k in ("layers", "units", "dropout")}, search=config, inputs=[*roadmap.SAFE, "disagreement", "average score"],
                          input_mean=scale[0].tolist(), input_std=scale[1].tolist()), scores)
    torch.save(nets[i].state_dict(), MODELS / "adaptive" / "gate.pt")
    study.write("hybrid_adaptive", dict(chosen=chosen, trials=trials, use=use))
    print("chosen gate", chosen, use, flush=True)


# ---- feature level ----------------------------------------------------------------------------
def load_encoder(fold):
    data, setting = ff.Source("data/raw/flights.csv"), study.load(OUT / "flightformer2.json")["setting"]
    data.scale(np.flatnonzero((data.day <= ENCODERS[fold] - LAG + 1) & data.usable))
    data.temporal = setting["temporal"]
    model = ff.make_model(data, setting)
    model.load_state_dict(torch.load(WORK / f"flightformer2_{fold}.pt", weights_only=True))
    return data, model.eval()


@torch.inference_mode()
def encode(model, data, index, out, place):
    """Writes embeddings row by row and returns the delay output computed from what was written."""
    logits = np.empty(len(index), dtype=np.float32)
    for i in range(0, len(index), 8192):
        e = model.embed(*data.batch(index[i:i + 8192])).numpy().astype(np.float16)
        out[place[i:i + 8192]] = e
        logits[i:i + 8192] = model.head[2:](torch.from_numpy(e.astype(np.float32)))[:, 0].numpy()
    return logits


def embeddings(fold, new=None, tag="unseen"):
    """Embeddings of one Transformer for 2015 (row = row of meta.npz) and for a 2016 folder."""
    new = new or study.NEW
    old_path, new_path = WORK / f"embedding_{fold}.npy", WORK / f"embedding_{fold}_{tag}.npy"
    ids = WORK / f"embedding_{fold}_id.npy"
    if not (ids.exists() and new_path.exists()):
        data, model = load_encoder(fold)
        flight = np.load(WORK / "meta.npz")["id"]
        if not ids.exists():
            first = 7 if fold == 1 else 1
            index = np.flatnonzero(data.month >= first)
            out = np.lib.format.open_memmap(old_path, mode="w+", dtype=np.float16, shape=(len(data.y), HIDDEN))
            again = encode(model, data, index, out, index)
            out.flush()
            # Each embedding must give back the prediction stored for the same flight.
            check = np.isin(data.month[index], ff.FOLDS[fold][1])
            gap = np.abs(again[check] - np.load(WORK / "ff2.npy", mmap_mode="r")[index[check], 0])
            print(f"encoder {fold}: {len(index):,} flights, largest gap to stored predictions {gap.max():.4f}", flush=True)
            assert gap.max() < .1 and gap.mean() < .005
            np.save(ids, flight)
        if not new_path.exists():
            before, study.NEW = study.NEW, new
            study.swap_to_2016(data)
            study.NEW = before
            index = np.arange(len(data.table))
            out = np.lib.format.open_memmap(new_path, mode="w+", dtype=np.float16, shape=(len(index), HIDDEN))
            encode(model, data, index, out, index)
            out.flush()
    assert np.array_equal(np.load(ids), np.load(WORK / "meta.npz")["id"])
    return np.load(old_path, mmap_mode="r"), np.load(new_path, mmap_mode="r")


class Combined(SequenceData):
    """The 146 XGBoost inputs followed by the embedding of the same flight."""

    def __init__(self, table, pca=None):
        super().__init__()
        self.embedding, self.pca, self.base = table, pca, len(self.columns)
        self.columns = self.columns + [f"E{i + 1}" for i in range(pca.n_components_ if pca else HIDDEN)]

    def rows(self, index, cols):
        return self.join(super().rows(index, cols[cols < self.base]), self.embedding[index])

    def join(self, x, e):
        e = np.asarray(e, dtype=np.float32)
        return np.concatenate([x, self.pca.transform(e).astype(np.float32) if self.pca else e], axis=1)


def feature(world, x, t, config):
    """separate: encoder learned from January-June, XGBoost from July-September, so no flight teaches both.
    shared: both learn from January-September, more data but embeddings of flights the encoder has already seen.
    October was seen by neither, so it is a fair judge."""
    y, day = world.y["october"], world.data.day
    summer = np.flatnonzero((day > 181) & (day <= OCTOBER_FIRST - LAG) & world.data.usable)
    sample = np.sort(np.random.default_rng(42).choice(world.data.fit, config["sample"], replace=False))
    trials, best = [], (None, -1)

    def attempt(design, pca, index, keep=False):
        fold = dict(separate=1, shared=2)[design]
        old, new = embeddings(fold)
        reduce = None
        if pca:
            part = np.sort(np.random.default_rng(0).choice(index, 200_000, replace=False))
            reduce = PCA(pca, random_state=0).fit(np.asarray(old[part], dtype=np.float32))
        data = Combined(old, reduce)
        cols, started = np.arange(len(data.columns)), perf_counter()
        model = boost(data, index, cols, 0., Settings.rounds, 42, **Settings.params)
        seconds, s = perf_counter() - started, predict(data, model, data.october, cols)
        row = dict(design=design, embedding=f"PCA to {pca}" if pca else f"all {HIDDEN}", train_rows=len(index), october_ap=float(average_precision_score(y, s)), seconds=seconds,
                   explained_variance=float(reduce.explained_variance_ratio_.sum()) if reduce else 1.)
        trials.append(row)
        print(row, flush=True)
        return row, (design, pca, index, reduce, data, model, s, new)

    def control(name, index):
        cols = np.arange(len(world.data.columns))
        s = predict(world.data, boost(world.data, index, cols, 0., Settings.rounds, 42, **Settings.params), world.data.october, cols)
        trials.append(dict(design=name, embedding="none (control)", train_rows=len(index), october_ap=float(average_precision_score(y, s))))
        print(trials[-1], flush=True)
    kept = {}
    for design in config["designs"]:
        index = summer if design == "separate" else sample
        control(design, index)
        for pca in config["pca"]:
            row, fit = attempt(design, pca, index)
            if design not in kept or row["october_ap"] > kept[design][0]["october_ap"]:
                kept[design] = row, fit
            study.write("hybrid_feature", dict(trials=trials))
    if "shared" in kept:  # train the best shared version on every flight
        kept["shared"] = attempt("shared", kept["shared"][1][1], world.data.fit)
    row, (design, pca, index, reduce, data, model, s, new) = max(kept.values(), key=lambda v: v[0]["october_ap"])
    cols = np.arange(len(data.columns))
    every = np.arange(data.base)
    fresh = np.concatenate([model.inplace_predict(data.join(world.rows("unseen_2016", every)[i:i + 200_000], new[i:i + 200_000])) for i in range(0, len(new), 200_000)])
    scores = dict(october=logit(s), november_december=logit(predict(data, model, data.test, cols)), unseen_2016=logit(fresh))
    save("feature", dict(design=design, pca=pca, encoder=f"flightformer2_{dict(separate=1, shared=2)[design]}.pt", train_rows=len(index)), scores)
    model.save_model(MODELS / "feature" / "xgboost.ubj")
    if reduce:
        np.savez(MODELS / "feature" / "pca.npz", mean=reduce.mean_, components=reduce.components_)
    gain = model.get_score(importance_type="total_gain")
    total = sum(gain.values())
    study.write("hybrid_feature", dict(trials=trials, chosen=row, embedding_share_of_gain=sum(v for k, v in gain.items() if int(k[1:]) >= data.base) / total))
    print("chosen feature-level model", row, flush=True)


def score_feature(world, new, tag):
    """The saved feature-level model on a 2016 folder."""
    folder = MODELS / "feature"
    config = json.loads((folder / "config.json").read_text())
    table = embeddings(dict(separate=1, shared=2)[config["design"]], new, tag)[1]
    model, cols = xgb.Booster(model_file=folder / "xgboost.ubj"), np.arange(len(world.data.columns))
    reduce = np.load(folder / "pca.npz") if config["pca"] else None
    out = []
    for i in range(0, len(table), 200_000):
        e = np.asarray(table[i:i + 200_000], dtype=np.float32)
        e = ((e - reduce["mean"]) @ reduce["components"].T).astype(np.float32) if reduce else e
        out.append(model.inplace_predict(np.concatenate([world.rows("unseen_2016", cols)[i:i + 200_000], e], axis=1)))
    return logit(np.concatenate(out))


# ---- comparison -------------------------------------------------------------------------------
def compare(world, x, t):
    models = {k: dict(np.load(WORK / f"scores_hybrid_{k}.npz")) for k in KINDS if (WORK / f"scores_hybrid_{k}.npz").exists()}
    if "feature" in models:
        models["feature_and_transformer"] = study.blend(models["feature"], t)
    result = {k: study.report(world, v) for k, v in models.items()}
    study.write("hybrid_compare", dict(models=result, best_on_october=max(result, key=lambda k: result[k]["october"]["ap"]),
                                       tests=study.significance(world, models | dict(xgboost_sequence=x), [(k, "fixed") for k in models if k != "fixed"] + [("feature", "xgboost_sequence")])))
    for k, v in result.items():
        print(f"{k:26s}", {p: (round(100 * r["ap"], 2), round(100 * r["f1"], 2)) for p, r in v.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/fusion_modes.json")
    parser.add_argument("--fusion", choices=[*KINDS, "compare"], help="overrides the config file")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads(Path(args.config).read_text())
    kind, world = args.fusion or config["fusion"], study.World()
    x, t = roadmap.experts(world)
    if kind == "compare":
        return compare(world, x, t)
    globals()[kind](world, x, t, config[kind])
    s = dict(np.load(WORK / f"scores_hybrid_{kind}.npz"))
    print(kind, {p: (round(100 * r["ap"], 2), round(100 * r["f1"], 2)) for p, r in study.report(world, s).items()}, "HYBRID DONE", flush=True)


if __name__ == "__main__":
    main()
