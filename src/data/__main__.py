import argparse
import sys

from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="Phase 1: data audit and chronological split")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    try:
        run(args.config)
    except FileNotFoundError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
