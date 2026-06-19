from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from path_engine.dto_client import DefiTheOddsClient
from path_engine.engines.base import PathEngine
from path_engine.evaluation import evaluate_forecast
from path_engine.models import ValidationResult
from path_engine.paths import return_paths_to_prices, returns_from_closes
from path_engine.plotting import (
    ChartLayers,
    add_layer_toggles,
    finalize_chart,
    plot_simulated_paths,
    plot_summary_layers,
    show_chart,
)
from path_engine.validators import validate_ticker as _validate_ticker
from path_engine.sdk import generate_paths

DEFAULT_LOOKBACK = 500
DEFAULT_HISTORY_CANDLES = 120


def validate(
    asset: str,
    paths: int,
    step_back: int,
    horizon: int,
    lookback: int = DEFAULT_LOOKBACK,
    history_candles: int = DEFAULT_HISTORY_CANDLES,
    *,
    engine: PathEngine | None = None,
    client: DefiTheOddsClient | None = None,
    candles: pd.DataFrame | None = None,
    show: bool = True,
    output_path: str | None = None,
) -> ValidationResult:
    """Step back in history, generate paths, and plot against the actual outcome."""
    _validate_ticker(asset)
    if step_back < 1:
        raise ValueError("step_back must be at least 1.")
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if paths < 100 or paths > 1000:
        raise ValueError("paths must be between 100 and 1000.")

    dto_client = client or DefiTheOddsClient()
    if candles is None:
        candle_count = max(lookback + step_back + horizon + 500, history_candles + step_back + horizon)
        candles = dto_client.fetch_candles(asset, candle_count)

    anchor_idx = len(candles) - step_back - 1
    if anchor_idx < lookback + horizon:
        raise ValueError("Not enough history before the anchor point for this lookback and horizon.")

    history = candles.iloc[: anchor_idx + 1].copy()
    actual_end = min(anchor_idx + 1 + horizon, len(candles))
    actual_segment = candles.iloc[anchor_idx + 1 : actual_end].copy()
    actual_candles = len(actual_segment)

    if actual_candles == 0:
        raise ValueError("No actual candles available after the anchor point.")

    result = generate_paths(
        asset,
        num_paths=paths,
        horizon=horizon,
        lookback=lookback,
        engine=engine,
        client=dto_client,
        candles=history,
    )

    anchor_close = float(history["close"].iloc[-1])
    anchor_time = history["datetime"].iloc[-1]
    actual_prices = actual_segment["close"].to_numpy(dtype=float)
    actual_returns = returns_from_closes(np.concatenate([[anchor_close], actual_prices]))

    forecast_returns = result.paths[:, :actual_candles].sum(axis=1)
    actual_cumulative_return = float(actual_returns.sum())
    metrics = evaluate_forecast(forecast_returns, actual_cumulative_return)

    validation = ValidationResult(
        ticker=asset,
        step_back=step_back,
        horizon=horizon,
        num_paths=paths,
        anchor_time=anchor_time,
        paths=result.paths,
        actual_returns=actual_returns,
        actual_prices=actual_prices,
        features=result.features,
        metrics=metrics,
        metadata={
            "anchor_close": anchor_close,
            "anchor_idx": anchor_idx,
            "actual_candles": actual_candles,
            "actual_cumulative_return": actual_cumulative_return,
            "lookback": lookback,
        },
    )

    _plot_validation(
        candles=candles,
        validation=validation,
        history_candles=history_candles,
        show=show,
        output_path=output_path,
    )
    return validation


def _plot_validation(
    candles: pd.DataFrame,
    validation: ValidationResult,
    history_candles: int,
    show: bool,
    output_path: str | None,
) -> None:
    anchor_idx = validation.metadata["anchor_idx"]
    actual_candles = validation.metadata["actual_candles"]
    history = candles.iloc[max(0, anchor_idx - history_candles + 1) : anchor_idx + 1]
    actual_segment = candles.iloc[anchor_idx + 1 : anchor_idx + 1 + actual_candles]

    anchor_close = float(history["close"].iloc[-1])
    anchor_time = history["datetime"].iloc[-1]
    step = history["datetime"].diff().dropna().median()

    simulated_prices = return_paths_to_prices(anchor_close, validation.paths)
    future_times = pd.to_datetime([anchor_time + step * (index + 1) for index in range(validation.horizon)])
    actual_times = actual_segment["datetime"].to_numpy()
    interactive = show and output_path is None

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(history["datetime"], history["close"], color="black", linewidth=2, label="History")
    path_lines = plot_simulated_paths(ax, future_times, simulated_prices)
    median_line, band = plot_summary_layers(ax, future_times, simulated_prices, median_label="Median simulated")
    actual_line, = ax.plot(
        actual_times,
        validation.actual_prices,
        color="limegreen",
        linewidth=3,
        marker="o",
        markersize=4,
        label="Actual path",
    )

    ax.axvline(anchor_time, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    if actual_candles < validation.horizon:
        last_actual_time = actual_segment["datetime"].iloc[-1]
        ax.axvline(last_actual_time, color="limegreen", linestyle=":", linewidth=1, alpha=0.8)

    if interactive:
        add_layer_toggles(
            fig,
            ChartLayers(
                simulated_paths=path_lines,
                median=median_line,
                band=band,
                actual=actual_line,
            ),
            include_actual=True,
        )

    finalize_chart(
        fig,
        ax,
        f"{validation.ticker} validation — stepped back {validation.step_back}c, "
        f"horizon {validation.horizon}c, actual {actual_candles}c | "
        f"return {validation.metadata['actual_cumulative_return']:.2%}",
        interactive=interactive,
    )
    show_chart(
        fig,
        show=show,
        output_path=output_path,
        saved_message="Saved validation chart to {}",
    )
