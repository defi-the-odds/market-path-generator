#!/usr/bin/env python3
"""Fit and save an isotonic bull-probability calibrator."""

from __future__ import annotations

import argparse
import json

from path_engine.calibration import fit_bull_calibrator
from path_engine.env import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit isotonic bull-probability calibrator on historical cycles.")
    parser.add_argument("ticker", help="BTC-USD or ETH-USD")
    parser.add_argument("--horizon", type=int, required=True, help="Forward horizon in candles")
    parser.add_argument("--cycles", type=int, default=500, help="Backtest cycles used for fitting")
    parser.add_argument("--holdout", type=float, default=0.2, help="Holdout fraction for evaluation")
    parser.add_argument("--lookback", type=int, default=500, help="Similarity lookback window")
    parser.add_argument("--paths", type=int, default=100, help="Paths generated per cycle")
    parser.add_argument("--seed", type=int, help="Random seed")
    args = parser.parse_args()

    load_dotenv()

    _, fit_result = fit_bull_calibrator(
        args.ticker,
        horizon=args.horizon,
        cycles=args.cycles,
        holdout_fraction=args.holdout,
        lookback=args.lookback,
        num_paths=args.paths,
        random_seed=args.seed,
    )

    print(json.dumps(fit_result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
