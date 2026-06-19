from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from path_engine.accuracy import bull_probability_calibration_error


def default_calibrator_path(ticker: str, horizon: int, directory: str | Path = "calibrators") -> Path:
    safe_ticker = ticker.replace("/", "-")
    return Path(directory) / f"{safe_ticker}_{horizon}h.json"


class BullProbabilityCalibrator:
    """Isotonic post-hoc calibrator for raw bull_probability scores."""

    def __init__(self, ticker: str = "", horizon: int = 0):
        self.ticker = ticker
        self.horizon = horizon
        self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    @property
    def is_fitted(self) -> bool:
        return hasattr(self._model, "X_thresholds_") and len(self._model.X_thresholds_) > 0

    def fit(self, predicted_probs: np.ndarray, actual_outcomes: np.ndarray) -> BullProbabilityCalibrator:
        predicted = np.clip(np.asarray(predicted_probs, dtype=float), 0.0, 1.0)
        actual = np.asarray(actual_outcomes, dtype=float)
        if len(predicted) < 10:
            raise ValueError("Need at least 10 samples to fit a calibrator.")
        self._model.fit(predicted, actual)
        return self

    def calibrate(self, probability: float) -> float:
        if not self.is_fitted:
            raise ValueError("Calibrator is not fitted.")
        return float(self._model.predict([probability])[0])

    def calibrate_many(self, probabilities: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Calibrator is not fitted.")
        predicted = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
        return np.clip(self._model.predict(predicted), 0.0, 1.0)

    def save(self, path: str | Path) -> None:
        if not self.is_fitted:
            raise ValueError("Calibrator is not fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ticker": self.ticker,
            "horizon": self.horizon,
            "x_thresholds": self._model.X_thresholds_.tolist(),
            "y_thresholds": self._model.y_thresholds_.tolist(),
        }
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> BullProbabilityCalibrator:
        payload = json.loads(Path(path).read_text())
        calibrator = cls(ticker=payload["ticker"], horizon=payload["horizon"])
        x = np.asarray(payload["x_thresholds"], dtype=float)
        y = np.asarray(payload["y_thresholds"], dtype=float)
        calibrator._model.fit(x, y)
        return calibrator


def load_calibrator_if_exists(
    ticker: str,
    horizon: int,
    directory: str | Path = "calibrators",
) -> BullProbabilityCalibrator | None:
    path = default_calibrator_path(ticker, horizon, directory)
    if not path.is_file():
        return None
    return BullProbabilityCalibrator.load(path)


@dataclass
class CalibrationFitResult:
    ticker: str
    horizon: int
    train_cycles: int
    holdout_cycles: int
    raw_holdout_calibration_error: float
    calibrated_holdout_calibration_error: float
    raw_holdout_brier_score: float
    calibrated_holdout_brier_score: float
    calibrator_path: str

    def as_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "horizon": self.horizon,
            "train_cycles": self.train_cycles,
            "holdout_cycles": self.holdout_cycles,
            "raw_holdout_calibration_error": self.raw_holdout_calibration_error,
            "calibrated_holdout_calibration_error": self.calibrated_holdout_calibration_error,
            "raw_holdout_brier_score": self.raw_holdout_brier_score,
            "calibrated_holdout_brier_score": self.calibrated_holdout_brier_score,
            "calibrator_path": self.calibrator_path,
        }


def brier_score(predicted_probs: np.ndarray, actual_outcomes: np.ndarray) -> float:
    predicted = np.asarray(predicted_probs, dtype=float)
    actual = np.asarray(actual_outcomes, dtype=float)
    return float(np.mean((predicted - actual) ** 2))


def fit_bull_calibrator(
    ticker: str,
    horizon: int,
    cycles: int,
    holdout_fraction: float = 0.2,
    *,
    calibrator_directory: str | Path = "calibrators",
    random_seed: int | None = None,
    **accuracy_kwargs,
) -> tuple[BullProbabilityCalibrator, CalibrationFitResult]:
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1.")
    if cycles < 50:
        raise ValueError("Use at least 50 cycles to fit a calibrator.")

    from path_engine.accuracy import run_accuracy

    accuracy = run_accuracy(
        ticker,
        horizon=horizon,
        cycles=cycles,
        random_seed=random_seed,
        **accuracy_kwargs,
    )

    holdout_count = max(10, int(cycles * holdout_fraction))
    train_count = cycles - holdout_count
    if train_count < 10:
        raise ValueError("Not enough train cycles after holdout split.")

    rng = np.random.default_rng(random_seed)
    indices = rng.permutation(cycles)
    train_idx = indices[:train_count]
    holdout_idx = indices[train_count:]

    bull_probs = accuracy.bull_probabilities
    actual_bull = (accuracy.realizations > 0).astype(float)

    calibrator = BullProbabilityCalibrator(ticker=ticker, horizon=horizon)
    calibrator.fit(bull_probs[train_idx], actual_bull[train_idx])

    calibrator_path = default_calibrator_path(ticker, horizon, calibrator_directory)
    calibrator.save(calibrator_path)

    holdout_bull = bull_probs[holdout_idx]
    holdout_actual = actual_bull[holdout_idx]
    calibrated_holdout = calibrator.calibrate_many(holdout_bull)

    fit_result = CalibrationFitResult(
        ticker=ticker,
        horizon=horizon,
        train_cycles=train_count,
        holdout_cycles=holdout_count,
        raw_holdout_calibration_error=bull_probability_calibration_error(holdout_bull, accuracy.realizations[holdout_idx]),
        calibrated_holdout_calibration_error=bull_probability_calibration_error(
            calibrated_holdout,
            accuracy.realizations[holdout_idx],
        ),
        raw_holdout_brier_score=brier_score(holdout_bull, holdout_actual),
        calibrated_holdout_brier_score=brier_score(calibrated_holdout, holdout_actual),
        calibrator_path=str(calibrator_path),
    )
    return calibrator, fit_result
