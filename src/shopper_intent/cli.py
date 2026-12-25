"""Command line entry point: train the model and write metrics."""
from __future__ import annotations

import argparse
import json

from .data import load_data
from .model import save_metrics, train_and_evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the shopper intent model.")
    parser.add_argument("--data", default="data/online_shoppers_intention.csv")
    parser.add_argument("--out", default="metrics.json")
    args = parser.parse_args(argv)

    df = load_data(args.data)
    metrics = train_and_evaluate(df)
    save_metrics(metrics, args.out)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
