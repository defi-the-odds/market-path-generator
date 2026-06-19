#!/usr/bin/env python3
"""Run the Path Engine quickstart from the command line."""

from __future__ import annotations

import argparse
import json

from path_engine import generate_paths
from path_engine.env import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate probabilistic future price paths.")
    parser.add_argument("ticker", nargs="?", default="BTC-USD", help="BTC-USD or ETH-USD")
    parser.add_argument("--paths", type=int, default=500, help="Number of simulated paths (100–1000)")
    parser.add_argument("--horizon", type=int, default=24, help="Forward horizon in candles")
    parser.add_argument("--lookback", type=int, default=500, help="Similarity lookback window")
    args = parser.parse_args()

    load_dotenv()

    result = generate_paths(
        args.ticker,
        num_paths=args.paths,
        horizon=args.horizon,
        lookback=args.lookback,
    )

    print(json.dumps(result.features.as_dict(), indent=2))
    print(f"\npaths shape: {result.paths.shape}")


if __name__ == "__main__":
    main()
