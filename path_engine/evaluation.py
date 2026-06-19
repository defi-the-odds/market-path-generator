import numpy as np

from path_engine.models import EvaluationMetrics


def crps(forecast_samples: np.ndarray, observed_value: float) -> float:
    """Continuous Ranked Probability Score for a single target."""
    samples = np.asarray(forecast_samples, dtype=float)
    term_one = np.mean(np.abs(samples - observed_value))
    term_two = 0.5 * np.mean(np.abs(samples[:, None] - samples[None, :]))
    return float(term_one - term_two)


def coverage_error(forecast_samples: np.ndarray, observed_value: float, alpha: float = 0.9) -> float:
    """Absolute error between nominal and empirical interval coverage."""
    lower = np.percentile(forecast_samples, (1 - alpha) / 2 * 100)
    upper = np.percentile(forecast_samples, (1 + alpha) / 2 * 100)
    covered = 1.0 if lower <= observed_value <= upper else 0.0
    return float(abs(covered - alpha))


def calibration_score(forecast_samples: np.ndarray, observed_value: float) -> float:
    """Mean absolute error between forecast CDF and step function at the realized value."""
    samples = np.sort(np.asarray(forecast_samples, dtype=float))
    forecast_cdf = np.arange(1, len(samples) + 1) / len(samples)
    observed_cdf = float(np.searchsorted(samples, observed_value, side="right") / len(samples))
    return float(np.mean(np.abs(forecast_cdf - observed_cdf)))


def evaluate_forecast(forecast_samples: np.ndarray, observed_value: float) -> EvaluationMetrics:
    """Probabilistic scoring for a single horizon forecast."""
    return EvaluationMetrics(
        crps=crps(forecast_samples, observed_value),
        coverage_error=coverage_error(forecast_samples, observed_value),
        calibration_score=calibration_score(forecast_samples, observed_value),
    )
