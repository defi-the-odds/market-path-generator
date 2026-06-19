#!/usr/bin/env python3
"""Backtest point predictions from path simulations and report R²."""

from __future__ import annotations

import argparse
import json

from path_engine.accuracy import run_accuracy
from path_engine.env import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Random historical anchors: predict horizon return vs realization, report accuracy metrics.",
    )
    parser.add_argument("ticker", help="BTC-USD or ETH-USD")
    parser.add_argument("--horizon", type=int, required=True, help="Forward horizon in candles")
    parser.add_argument("--cycles", type=int, required=True, help="Number of random backtest cycles")
    parser.add_argument("--method", choices=["mean", "median"], default="median", help="Point prediction")
    parser.add_argument("--lookback", type=int, default=500, help="Similarity lookback window")
    parser.add_argument("--paths", type=int, default=100, help="Paths per cycle (100–1000)")
    parser.add_argument("--seed", type=int, help="Random seed for reproducibility")
    args = parser.parse_args()

    load_dotenv()

    result = run_accuracy(
        args.ticker,
        horizon=args.horizon,
        cycles=args.cycles,
        lookback=args.lookback,
        num_paths=args.paths,
        method=args.method,
        random_seed=args.seed,
    )

    print(json.dumps(result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
