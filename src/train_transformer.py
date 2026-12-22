"""M4 training. No feature rows after June are read by this stage."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from src.data.pipeline import load_config
from src.evaluation.harness import peak_mb
from src.features.schedule import digest
from src.models.tabtransformer import CATS, NUMS, TabTransformer, encode, fit_preprocessor

CONFIG = Path("configs/tabtransformer.yaml")
LOG = Path("results/metrics/phase4")
ROOT = Path("data/phase4")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init():
    cfg = load_config(CONFIG)
    if digest(cfg["features"]) != cfg["feature_sha256"]:
        raise ValueError("Feature checksum changed")
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for path in [LOG, ROOT]:
        path.mkdir(parents=True, exist_ok=True)
    return cfg


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)


def training_mask(day):
    m = pl.col("MONTH")
    return (m < 6) | ((m == 6) & (pl.col("DAY") < day))


def cohort(cfg, pilot):
    data = pl.scan_parquet(cfg["features"]).filter(
        (pl.col("SPLIT") == "train_transformer") & pl.col("MONTH").is_between(1, 6))
    train = data.filter(training_mask(cfg["holdout_day"]))
    valid = data.filter(~training_mask(cfg["holdout_day"])).collect()
    n = train.select(pl.len()).collect().item()
    if pilot:
        idx = np.sort(np.random.default_rng(cfg["seed"]).choice(n, cfg["pilot_rows"], replace=False))
        sampled = train.with_row_index("_row").filter(pl.col("_row").is_in(idx)).collect()
        return lambda: iter([sampled]), len(sampled), valid
    def frames():
        for m in range(1, 7):
            yield train.filter(pl.col("MONTH") == m).collect()
    return frames, n, valid


def prepare(frames, n, minimum):
    state = fit_preprocessor(frames, minimum)
    cats = torch.empty((n, len(CATS)), dtype=torch.int32)
    nums = torch.empty((n, len(NUMS)), dtype=torch.float32)
    labels = torch.empty(n)
    scaler = StandardScaler()
    pos = 0
    for frame in frames():
        ix = slice(pos, pos+len(frame))
        cats[ix], nums[ix] = encode(frame, state)
        labels[ix] = torch.tensor(frame["IS_DELAYED"].to_numpy(), dtype=torch.float32)
        for batch in nums[ix].split(50000):
            scaler.partial_fit(batch.numpy())
        pos += len(frame)
    if pos != n:
        raise ValueError("Training count mismatch")
    state.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    nums.sub_(torch.tensor(state["mean"])).div_(torch.tensor(state["scale"]))
    return state, cats, nums, labels


@torch.inference_mode()
def scores(model, cat, num, size):
    model.eval()
    return torch.cat([model(c.to(DEVICE), x.to(DEVICE)).sigmoid().cpu()
                      for c, x in zip(cat.split(size), num.split(size))]).numpy()


def restore(path, cfg):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["config"] != cfg or obj["state"]["cats"] != CATS or obj["state"]["nums"] != NUMS:
        raise ValueError("Incompatible M4 checkpoint")
    model = TabTransformer(obj["state"], **cfg["architecture"])
    model.load_state_dict(obj["weights"])
    return model.to(DEVICE).eval().requires_grad_(False), obj["state"]


def train(pilot):
    cfg = init()
    name = "pilot" if pilot else "m4"
    path = ROOT / (name+".pt")
    log = LOG / (name+".json")
    if log.exists():
        raise FileExistsError(log)
    if not pilot:
        result = json.loads((LOG/"pilot.json").read_text())
        if not result["passed"] or result["config_sha256"] != digest(CONFIG):
            raise ValueError("Pilot gate failed")
    start = time.perf_counter()
    frames, n, valid = cohort(cfg, pilot)
    state, cats, nums, labels = prepare(frames, n, cfg["min_frequency"])
    vc, vn = encode(valid, state)
    vy = valid["IS_DELAYED"].to_numpy()
    model = TabTransformer(state, **cfg["architecture"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    ratio = float((n-labels.sum()) / labels.sum())
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=DEVICE))
    batch = cfg["batch_size"]
    print(name, n, len(vy), DEVICE, flush=True)
    history, best, best_epoch = [], -1, 0
    started = time.perf_counter()
    for epoch in range(1, cfg["pilot_epochs" if pilot else "epochs"]+1):
        model.train()
        loss_sum = 0.
        ts = time.perf_counter()
        for b, idx in enumerate(torch.randperm(n).split(batch)):
            optimizer.zero_grad(set_to_none=True)
            logits = model(cats[idx].to(DEVICE), nums[idx].to(DEVICE))
            loss = criterion(logits, labels[idx].to(DEVICE))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
            if b and b % 500 == 0:
                print(name, epoch, b, round(time.perf_counter()-ts, 1), flush=True)
        prob = scores(model, vc, vn, batch)
        ap = float(average_precision_score(vy, prob))
        if not np.isfinite(loss_sum):
            raise ValueError("Non-finite loss")
        history.append(dict(epoch=epoch, loss=loss_sum/n, ap=ap, seconds=time.perf_counter()-ts))
        print(name, history[-1], flush=True)
        if ap > best:
            best, best_epoch = ap, epoch
            tmp = path.with_suffix(".tmp")
            torch.save(dict(config=cfg, state=state, weights=model.state_dict(), epoch=epoch), tmp)
            tmp.replace(path)
        if epoch - best_epoch >= cfg["patience"]:
            break
    duration = time.perf_counter()-started
    loaded, fitted = restore(path, cfg)
    again = scores(loaded, *encode(valid, fitted), batch)
    if not np.isclose(average_precision_score(vy, again), best):
        raise ValueError("Reloaded AP mismatch")
    saved = LOG / (name+"_june.parquet")
    valid.select("FLIGHT_ID", "IS_DELAYED").with_columns(pl.Series("probability", again)).write_parquet(
        ROOT / saved.name)
    record = dict(model=name, config_sha256=digest(CONFIG), seed=cfg["seed"], training_rows=n,
                  validation_rows=len(vy), prevalence=float(vy.mean()), best_ap=best, best_epoch=best_epoch,
                  pos_weight=ratio, epochs=history, preprocessing_seconds=started-start, training_seconds=duration,
                  parameter_count=sum(p.numel() for p in model.parameters()), checkpoint_sha256=digest(path),
                  device=str(DEVICE), torch=str(torch.__version__), peak_mb=peak_mb(),
                  gpu_mb=torch.cuda.max_memory_allocated()/2**20 if DEVICE.type=="cuda" else None,
                  predictions=str(ROOT / saved.name),
                  passed=bool(best > vy.mean() and history[-1]["loss"] < history[0]["loss"]))
    write(log, record)
    if not record["passed"]:
        raise ValueError("Inspect June performance before proceeding")


if __name__ == "__main__":
    if sys.argv[1] not in ("pilot", "full"):
        raise ValueError("Expected pilot or full")
    train(sys.argv[1] == "pilot")
