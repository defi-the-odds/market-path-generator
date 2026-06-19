from dataclasses import dataclass, field
from typing import Any

import numpy as np

SUPPORTED_TICKERS = ("BTC-USD", "ETH-USD")


@dataclass
class PathFeatures:
    bull_probability: float
    bear_probability: float
    expected_return: float
    median_return: float
    tail_risk: float
    volatility_forecast: float
    drawdown_probability: float
    breakout_probability: float
    bull_probability_calibrated: float | None = None

    def as_dict(self) -> dict[str, float]:
        payload = {
            "bull_probability": self.bull_probability,
            "bear_probability": self.bear_probability,
            "expected_return": self.expected_return,
            "median_return": self.median_return,
            "tail_risk": self.tail_risk,
            "volatility_forecast": self.volatility_forecast,
            "drawdown_probability": self.drawdown_probability,
            "breakout_probability": self.breakout_probability,
        }
        if self.bull_probability_calibrated is not None:
            payload["bull_probability_calibrated"] = self.bull_probability_calibrated
        return payload


@dataclass
class PathResult:
    ticker: str
    paths: np.ndarray
    features: PathFeatures
    horizon: int
    num_paths: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "paths": self.paths.tolist(),
            "features": self.features.as_dict(),
            "horizon": self.horizon,
            "num_paths": self.num_paths,
            "metadata": self.metadata,
        }


@dataclass
class EvaluationMetrics:
    crps: float
    coverage_error: float
    calibration_score: float

    def as_dict(self) -> dict[str, float]:
        return {
            "crps": self.crps,
            "coverage_error": self.coverage_error,
            "calibration_score": self.calibration_score,
        }


@dataclass
class ValidationResult:
    ticker: str
    step_back: int
    horizon: int
    num_paths: int
    anchor_time: Any
    paths: np.ndarray
    actual_returns: np.ndarray
    actual_prices: np.ndarray
    features: PathFeatures
    metrics: EvaluationMetrics
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "step_back": self.step_back,
            "horizon": self.horizon,
            "num_paths": self.num_paths,
            "anchor_time": str(self.anchor_time),
            "features": self.features.as_dict(),
            "metrics": self.metrics.as_dict(),
            "actual_cumulative_return": float(self.actual_returns.sum()),
            "metadata": self.metadata,
        }
