#!/usr/bin/env python3
"""Plot recent price history with simulated future paths."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from path_engine import generate_paths
from path_engine.dto_client import DefiTheOddsClient
from path_engine.env import load_dotenv
from path_engine.paths import return_paths_to_prices
from path_engine.plotting import (
    ChartLayers,
    add_layer_toggles,
    finalize_chart,
    plot_simulated_paths,
    plot_summary_layers,
    show_chart,
)


def plot_paths(
    ticker: str,
    history_candles: int,
    num_paths: int,
    horizon: int,
    lookback: int,
    output_path: str | None,
) -> None:
    client = DefiTheOddsClient()
    candle_count = max(lookback + horizon + 500, history_candles + horizon + 50)
    candles = client.fetch_candles(ticker, candle_count)

    result = generate_paths(
        ticker,
        num_paths=num_paths,
        horizon=horizon,
        lookback=lookback,
        client=client,
        candles=candles,
    )

    history = candles.tail(history_candles).copy()
    last_close = float(history["close"].iloc[-1])
    last_time = history["datetime"].iloc[-1]
    step = history["datetime"].diff().dropna().median()

    price_paths = return_paths_to_prices(last_close, result.paths)
    future_times = pd.to_datetime([last_time + step * (index + 1) for index in range(horizon)])
    interactive = output_path is None

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(history["datetime"], history["close"], color="black", linewidth=2, label="History")

    path_lines = plot_simulated_paths(ax, future_times, price_paths)
    median_line, band = plot_summary_layers(ax, future_times, price_paths)
    ax.axvline(last_time, color="gray", linestyle="--", linewidth=1, alpha=0.7)

    if interactive:
        add_layer_toggles(fig, ChartLayers(simulated_paths=path_lines, median=median_line, band=band))

    finalize_chart(
        fig,
        ax,
        f"{ticker} — last {history_candles} candles + {num_paths} simulated paths ({horizon}h)",
        interactive=interactive,
    )
    show_chart(fig, show=True, output_path=output_path, saved_message="Saved chart to {}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot recent candles with simulated future paths.")
    parser.add_argument("ticker", nargs="?", default="BTC-USD", help="BTC-USD or ETH-USD")
    parser.add_argument(
        "-x",
        "--history",
        type=int,
        default=120,
        help="Number of recent candles to show (default: 120)",
    )
    parser.add_argument("--paths", type=int, default=100, help="Number of paths to draw (default: 100)")
    parser.add_argument("--horizon", type=int, default=24, help="Forward horizon in candles (default: 24)")
    parser.add_argument("--lookback", type=int, default=500, help="Similarity lookback window (default: 500)")
    parser.add_argument("-o", "--output", help="Save chart to file instead of opening a window")
    args = parser.parse_args()

    load_dotenv()
    plot_paths(
        ticker=args.ticker,
        history_candles=args.history,
        num_paths=args.paths,
        horizon=args.horizon,
        lookback=args.lookback,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
