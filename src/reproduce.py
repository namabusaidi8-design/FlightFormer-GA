"""Rebuild the two-hour results.

    python -m src.reproduce saved    use the published models (no training) and check the scores
    python -m src.reproduce full     retrain everything from the raw files (many hours)

Both need data/processed/features_v1.parquet (Git LFS), data/raw/flights.csv and
data/raw/2016/*.zip. See RUN_TWO_HOUR.md. Finished steps are skipped, so a run can be resumed.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

RAW, CLEAN, MODELS = Path("data/two_hour"), Path("data/two_hour_clean"), Path("models/two_hour")
NEEDED = ("data/processed/features_v1.parquet", "data/raw/flights.csv", "data/raw/2016/bts_2016_1.zip",
          "data/raw/2016/bts_2016_2.zip", "data/raw/2016/bts_2016_3.zip")


def step(title, *command, clean=False, done=None):
    if done and Path(done).exists():
        print(f"[skip] {title}", flush=True)
        return
    print(f"\n[run ] {title}", flush=True)
    env = dict(os.environ, **(dict(TWO_HOUR_WORK=str(CLEAN), TWO_HOUR_OUT="results/two_hour_clean") if clean else {}))
    started = perf_counter()
    subprocess.run([sys.executable, "-m", *command], check=True, env=env)
    print(f"[done] {title} ({(perf_counter() - started) / 60:.1f} min)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["saved", "full"])
    mode = parser.parse_args().mode
    missing = [p for p in NEEDED if not Path(p).exists() or Path(p).stat().st_size < 1_000_000]
    if missing:
        raise SystemExit("Missing or incomplete files (see RUN_TWO_HOUR.md):\n  " + "\n  ".join(missing))
    step("Prepare table and tokens", "src.two_hour_hybrid", "prepare", done=RAW / "schema.json")
    step("Live airport and aircraft features", "src.live_features", done=RAW / "live.txt")
    step("Hide aircraft information after late swaps", "src.clean_aircraft", "prepare", done=CLEAN / "meta.npz")
    if mode == "saved":
        for path in MODELS.iterdir():
            if path.suffix in (".ubj", ".txt", ".pt") and not (CLEAN / path.name).exists():
                shutil.copy(path, CLEAN)
    stage = "apply" if mode == "saved" else "train"
    step("Transformer outputs", "src.flightformer2", stage, clean=True, done=CLEAN / "ff2.npy")
    step("Transformer outputs without temporal attention", "src.flightformer2", stage, "--no-temporal", clean=True, done=CLEAN / "ff2_no_temporal.npy")
    step("Classifiers", "src.clean_aircraft", "run", clean=True)
    step("Build 2016 inputs", "src.unseen_2016", "build", clean=True, done="data/unseen/build.json")
    step("Score and compare with the published results", "src.unseen_2016", "verify", clean=True)


if __name__ == "__main__":
    main()
