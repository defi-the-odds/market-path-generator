from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from path_engine.dto_client import DefiTheOddsClient
from path_engine.engines.bootstrap import BootstrapEngine
from path_engine.paths import returns_from_closes
from path_engine.validators import validate_ticker as _validate_ticker

DEFAULT_LOOKBACK = 500
DEFAULT_PATHS = 100
FEATURE_WARMUP = 30
INTERVAL_ALPHA = 0.9


@dataclass
class AccuracyResult:
    ticker: str
    horizon: int
    cycles: int
    method: str
    r_squared: float
    directional_accuracy: float
    correlation: float
    interval_coverage: float
    coverage_error: float
    bull_probability_calibration_error: float
    predictions: np.ndarray
    realizations: np.ndarray
    bull_probabilities: np.ndarray
    anchor_times: list

    def as_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "horizon": self.horizon,
            "cycles": self.cycles,
            "method": self.method,
            "r_squared": self.r_squared,
            "directional_accuracy": self.directional_accuracy,
            "correlation": self.correlation,
            "interval_coverage": self.interval_coverage,
            "coverage_error": self.coverage_error,
            "bull_probability_calibration_error": self.bull_probability_calibration_error,
            "mean_error": float(np.mean(self.predictions - self.realizations)),
            "mean_abs_error": float(np.mean(np.abs(self.predictions - self.realizations))),
        }


def r_squared(predictions: np.ndarray, realizations: np.ndarray) -> float:
    predictions = np.asarray(predictions, dtype=float)
    realizations = np.asarray(realizations, dtype=float)
    residual_sum = np.sum((realizations - predictions) ** 2)
    total_sum = np.sum((realizations - realizations.mean()) ** 2)
    if total_sum == 0:
        return float("nan")
    return float(1 - residual_sum / total_sum)


def directional_accuracy(predictions: np.ndarray, realizations: np.ndarray) -> float:
    predicted_up = predictions > 0
    actual_up = realizations > 0
    return float(np.mean(predicted_up == actual_up))


def prediction_correlation(predictions: np.ndarray, realizations: np.ndarray) -> float:
    if len(predictions) < 2:
        return float("nan")
    if np.std(predictions) == 0 or np.std(realizations) == 0:
        return float("nan")
    return float(np.corrcoef(predictions, realizations)[0, 1])


def interval_coverage(path_cumulative_returns: list[np.ndarray], realizations: np.ndarray) -> float:
    lower_percentile = (1 - INTERVAL_ALPHA) / 2 * 100
    upper_percentile = (1 + INTERVAL_ALPHA) / 2 * 100
    covered = []
    for cumulative_returns, actual in zip(path_cumulative_returns, realizations):
        lower = np.percentile(cumulative_returns, lower_percentile)
        upper = np.percentile(cumulative_returns, upper_percentile)
        covered.append(lower <= actual <= upper)
    return float(np.mean(covered))


def bull_probability_calibration_error(bull_probabilities: np.ndarray, realizations: np.ndarray) -> float:
    actual_bull = (realizations > 0).astype(float)
    return float(np.mean(np.abs(bull_probabilities - actual_bull)))


def point_prediction(cumulative_returns: np.ndarray, method: str) -> float:
    if method == "mean":
        return float(np.mean(cumulative_returns))
    if method == "median":
        return float(np.median(cumulative_returns))
    raise ValueError("method must be 'mean' or 'median'.")


def realized_return(candles: pd.DataFrame, anchor_idx: int, horizon: int) -> float:
    closes = candles["close"].iloc[anchor_idx : anchor_idx + horizon + 1].to_numpy(dtype=float)
    return float(returns_from_closes(closes).sum())


def run_accuracy(
    ticker: str,
    horizon: int,
    cycles: int,
    lookback: int = DEFAULT_LOOKBACK,
    num_paths: int = DEFAULT_PATHS,
    method: str = "median",
    *,
    client: DefiTheOddsClient | None = None,
    candles: pd.DataFrame | None = None,
    random_seed: int | None = None,
) -> AccuracyResult:
    _validate_ticker(ticker)
    if horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if cycles < 1:
        raise ValueError("cycles must be at least 1.")
    if method not in {"mean", "median"}:
        raise ValueError("method must be 'mean' or 'median'.")

    dto_client = client or DefiTheOddsClient()
    if candles is None:
        candle_count = max(lookback + horizon + 500, 3000)
        candles = dto_client.fetch_candles(ticker, candle_count)

    min_anchor = lookback + horizon + FEATURE_WARMUP
    max_anchor = len(candles) - horizon - 1
    if max_anchor < min_anchor:
        raise ValueError("Not enough candle history for the requested horizon and lookback.")

    rng = np.random.default_rng(random_seed)
    engine = BootstrapEngine(random_seed=random_seed)

    predictions = []
    realizations = []
    bull_probabilities = []
    path_cumulative_returns = []
    anchor_times = []
    attempts = 0
    max_attempts = cycles * 20

    while len(predictions) < cycles and attempts < max_attempts:
        attempts += 1
        anchor_idx = int(rng.integers(min_anchor, max_anchor + 1))
        history = candles.iloc[: anchor_idx + 1]
        try:
            paths = engine.generate(history, num_paths, horizon, lookback)
        except ValueError:
            continue

        cumulative_returns = paths.sum(axis=1)
        predictions.append(point_prediction(cumulative_returns, method))
        realizations.append(realized_return(candles, anchor_idx, horizon))
        bull_probabilities.append(float(np.mean(cumulative_returns > 0)))
        path_cumulative_returns.append(cumulative_returns)
        anchor_times.append(history["datetime"].iloc[-1])

    if len(predictions) < cycles:
        raise ValueError(f"Only completed {len(predictions)} of {cycles} cycles — try fewer cycles or more history.")

    prediction_array = np.asarray(predictions, dtype=float)
    realization_array = np.asarray(realizations, dtype=float)
    bull_probability_array = np.asarray(bull_probabilities, dtype=float)
    coverage = interval_coverage(path_cumulative_returns, realization_array)

    return AccuracyResult(
        ticker=ticker,
        horizon=horizon,
        cycles=cycles,
        method=method,
        r_squared=r_squared(prediction_array, realization_array),
        directional_accuracy=directional_accuracy(prediction_array, realization_array),
        correlation=prediction_correlation(prediction_array, realization_array),
        interval_coverage=coverage,
        coverage_error=float(abs(coverage - INTERVAL_ALPHA)),
        bull_probability_calibration_error=bull_probability_calibration_error(
            bull_probability_array,
            realization_array,
        ),
        predictions=prediction_array,
        realizations=realization_array,
        bull_probabilities=bull_probability_array,
        anchor_times=anchor_times,
    )
