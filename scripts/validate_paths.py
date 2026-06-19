#!/usr/bin/env python3
"""Backtest path generation by stepping back in history and comparing to actuals."""

from __future__ import annotations

import argparse
import json

from path_engine.env import load_dotenv
from path_engine.validation import validate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step back in history, generate paths, and plot against the actual outcome.",
    )
    parser.add_argument("asset", nargs="?", default="BTC-USD", help="BTC-USD or ETH-USD")
    parser.add_argument("--paths", type=int, default=100, help="Number of simulated paths (100–1000)")
    parser.add_argument(
        "--step-back",
        type=int,
        required=True,
        help="Candles to step back from now (actual overlay covers min(step-back, horizon))",
    )
    parser.add_argument("--horizon", type=int, default=24, help="Forward horizon in candles")
    parser.add_argument("--lookback", type=int, default=500, help="Similarity lookback window")
    parser.add_argument("-x", "--history", type=int, default=120, help="History candles to show on chart")
    parser.add_argument("-o", "--output", help="Save chart to file instead of opening a window")
    args = parser.parse_args()

    load_dotenv()

    result = validate(
        asset=args.asset,
        paths=args.paths,
        step_back=args.step_back,
        horizon=args.horizon,
        lookback=args.lookback,
        history_candles=args.history,
        show=args.output is None,
        output_path=args.output,
    )

    print(json.dumps(result.as_dict(), indent=2))


if __name__ == "__main__":
    main()
