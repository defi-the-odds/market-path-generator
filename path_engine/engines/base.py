from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from path_engine.models import PathFeatures

if TYPE_CHECKING:
    from path_engine.calibration import BullProbabilityCalibrator


class PathEngine(ABC):
    """Pluggable path generator interface."""

    @abstractmethod
    def generate(
        self,
        candles: pd.DataFrame,
        num_paths: int,
        horizon: int,
        lookback: int,
    ) -> np.ndarray:
        """Return shape (num_paths, horizon) array of future return sequences."""


def extract_path_features(
    paths: np.ndarray,
    dto_breakout_signal: float = 0.0,
    bull_calibrator: BullProbabilityCalibrator | None = None,
    neighbor_weights: np.ndarray | None = None,
    neighbor_cumulative_returns: np.ndarray | None = None,
) -> PathFeatures:
    """Derive probabilistic trading features from simulated return paths."""
    cumulative_returns = paths.sum(axis=1)
    path_volatility = paths.std(axis=1)

    if neighbor_weights is not None and neighbor_cumulative_returns is not None:
        weights = neighbor_weights / neighbor_weights.sum()
        bull_probability = float(np.sum(weights * (neighbor_cumulative_returns > 0)))
        bear_probability = float(np.sum(weights * (neighbor_cumulative_returns < 0)))
        expected_return = float(np.sum(weights * neighbor_cumulative_returns))
        median_return = float(np.median(neighbor_cumulative_returns))
    else:
        bull_probability = float(np.mean(cumulative_returns > 0))
        bear_probability = float(np.mean(cumulative_returns < 0))
        expected_return = float(np.mean(cumulative_returns))
        median_return = float(np.median(cumulative_returns))
    tail_risk = float(np.percentile(cumulative_returns, 5))
    volatility_forecast = float(np.mean(path_volatility))

    wealth = np.cumprod(1 + paths, axis=1)
    running_peak = np.maximum.accumulate(wealth, axis=1)
    drawdowns = (running_peak - wealth) / running_peak
    drawdown_probability = float(np.mean(drawdowns.max(axis=1) >= 0.05))

    breakout_threshold = 0.03
    simulated_breakout_rate = float(np.mean(cumulative_returns >= breakout_threshold))
    breakout_probability = float(np.clip((simulated_breakout_rate + dto_breakout_signal) / 2, 0, 1))

    bull_probability_calibrated = None
    if bull_calibrator is not None:
        bull_probability_calibrated = bull_calibrator.calibrate(bull_probability)

    return PathFeatures(
        bull_probability=bull_probability,
        bear_probability=bear_probability,
        expected_return=expected_return,
        median_return=median_return,
        tail_risk=tail_risk,
        volatility_forecast=volatility_forecast,
        drawdown_probability=drawdown_probability,
        breakout_probability=breakout_probability,
        bull_probability_calibrated=bull_probability_calibrated,
    )
