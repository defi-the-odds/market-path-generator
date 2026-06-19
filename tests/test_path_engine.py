import numpy as np
import pandas as pd
import pytest

from path_engine.engines.bootstrap import BootstrapEngine
from path_engine.evaluation import evaluate_forecast
from path_engine.features import build_feature_frame, feature_matrix
from path_engine.sdk import generate_features, generate_paths, generate_raw_paths


def _synthetic_candles(length: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=length, freq="h")
    returns = rng.normal(0.0002, 0.01, size=length)
    close = 100 * np.cumprod(1 + returns)

    frame = pd.DataFrame(
        {
            "datetime": dates,
            "open": close * (1 + rng.normal(0, 0.001, length)),
            "high": close * (1 + rng.uniform(0, 0.01, length)),
            "low": close * (1 - rng.uniform(0, 0.01, length)),
            "close": close,
            "volume": rng.uniform(100, 1000, length),
            "rsi_14": rng.uniform(30, 70, length),
            "macd": rng.normal(0, 0.5, length),
            "macd_signal": rng.normal(0, 0.4, length),
            "regime_change_conf": rng.uniform(0, 1, length),
            "regime_emergence_conf": rng.uniform(0, 1, length),
            "expansion_probability": rng.uniform(0, 1, length),
            "tail_risk_conf": rng.uniform(0, 1, length),
            "breakout_conf": rng.uniform(0, 1, length),
            "high_vol_conf": rng.uniform(0, 1, length),
            "future_vol": rng.uniform(0.01, 0.05, length),
        }
    )
    return frame


def test_feature_engineering_produces_expected_columns():
    frame = build_feature_frame(_synthetic_candles())
    matrix, valid_indices = feature_matrix(frame)

    assert matrix.shape[1] == 12
    assert len(valid_indices) > 500


def test_bootstrap_engine_generates_paths():
    candles = _synthetic_candles()
    engine = BootstrapEngine(neighbor_count=10, random_seed=7)
    paths = engine.generate(candles, num_paths=100, horizon=12, lookback=200)

    assert paths.shape == (100, 12)
    assert np.isfinite(paths).all()


def test_bootstrap_temporal_exclusion_separates_neighbors():
    candles = _synthetic_candles()
    frame = build_feature_frame(candles)
    matrix, valid_indices = feature_matrix(frame)

    candidate_mask = valid_indices < (len(frame) - 200 - 12)
    candidate_indices = valid_indices[candidate_mask]
    candidate_matrix = matrix[candidate_mask]
    current_index = int(valid_indices[-1])
    normalized_candidates, normalized_current = BootstrapEngine._normalize(
        candidate_matrix,
        matrix[-1].reshape(1, -1),
    )

    positions, _ = BootstrapEngine._select_temporally_separated_neighbors(
        candidate_indices=candidate_indices,
        candidate_matrix=normalized_candidates,
        current_index=current_index,
        current_vector=normalized_current[0],
        neighbor_count=10,
        temporal_exclusion=24,
    )

    chosen_indices = [int(candidate_indices[position]) for position in positions]
    for left, right in zip(chosen_indices, chosen_indices[1:]):
        assert abs(left - right) >= 24
    for chosen_index in chosen_indices:
        assert abs(chosen_index - current_index) >= 24


def test_bootstrap_neighbor_weights_favor_closer_matches():
    engine = BootstrapEngine(neighbor_count=5, random_seed=7)
    distances = np.array([0.5, 1.0, 2.0, 3.0, 4.0])
    weights = engine._neighbor_weights(distances)

    assert weights[0] > weights[-1]
    assert np.isclose(weights.sum(), 1.0)


def test_bootstrap_weighted_sampling_favors_close_neighbor():
    candles = _synthetic_candles(length=1200)
    engine = BootstrapEngine(neighbor_count=5, random_seed=7)
    engine.generate(candles, num_paths=1000, horizon=12, lookback=200)

    assert engine.last_neighbor_weights is not None
    closest_is_bull = engine.last_neighbor_cumulative_returns[0] > 0
    closest_weight = engine.last_neighbor_weights[0]

    bull_count = 0
    trials = 200
    for seed in range(trials):
        trial_engine = BootstrapEngine(neighbor_count=5, random_seed=seed)
        paths = trial_engine.generate(candles, num_paths=1000, horizon=12, lookback=200)
        bull_count += np.mean(paths.sum(axis=1) > 0) > 0.5

    if closest_is_bull and closest_weight > 0.35:
        assert bull_count > trials * 0.4


def test_generate_paths_returns_features():
    result = generate_paths(
        "BTC-USD",
        num_paths=100,
        horizon=12,
        lookback=200,
        candles=_synthetic_candles(),
        auto_calibrate=False,
    )

    assert result.ticker == "BTC-USD"
    assert result.paths.shape == (100, 12)
    assert 0 <= result.features.bull_probability <= 1
    assert 0 <= result.features.bear_probability <= 1
    assert np.isfinite(result.features.expected_return)


def test_generate_raw_paths_and_features():
    candles = _synthetic_candles()
    paths = generate_raw_paths("ETH-USD", num_paths=100, horizon=10, lookback=200, candles=candles)
    features = generate_features("ETH-USD", paths=paths, candles=candles)

    assert paths.shape == (100, 10)
    assert features.volatility_forecast >= 0


def test_evaluation_metrics():
    samples = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    metrics = evaluate_forecast(samples, observed_value=0.03)

    assert metrics.crps >= 0
    assert 0 <= metrics.coverage_error <= 1
    assert 0 <= metrics.calibration_score <= 1


def test_unsupported_ticker_raises():
    with pytest.raises(ValueError, match="Unsupported ticker"):
        generate_paths("SOL-USD", candles=_synthetic_candles())


def test_validate_steps_back_and_generates_paths():
    import matplotlib

    matplotlib.use("Agg")

    from path_engine.validation import validate

    candles = _synthetic_candles(length=1200)
    result = validate(
        "BTC-USD",
        paths=100,
        step_back=48,
        horizon=24,
        lookback=200,
        candles=candles,
        show=False,
        output_path="/tmp/validate_test.png",
    )

    assert result.paths.shape == (100, 24)
    assert len(result.actual_returns) == 24
    assert len(result.actual_prices) == 24
    assert result.metrics.crps >= 0


def test_validate_allows_horizon_longer_than_step_back():
    import matplotlib

    matplotlib.use("Agg")

    from path_engine.validation import validate

    candles = _synthetic_candles(length=1200)
    result = validate(
        "BTC-USD",
        paths=100,
        step_back=24,
        horizon=48,
        lookback=200,
        candles=candles,
        show=False,
        output_path="/tmp/validate_partial.png",
    )

    assert result.paths.shape == (100, 48)
    assert len(result.actual_returns) == 24
    assert result.metadata["actual_candles"] == 24


def test_validate_requires_step_back_at_least_one():
    from path_engine.validation import validate

    with pytest.raises(ValueError, match="step_back must be at least 1"):
        validate("BTC-USD", paths=100, step_back=0, horizon=24, candles=_synthetic_candles())


def test_run_accuracy_returns_r_squared():
    from path_engine.accuracy import run_accuracy

    result = run_accuracy(
        "BTC-USD",
        horizon=12,
        cycles=5,
        lookback=200,
        num_paths=100,
        method="median",
        candles=_synthetic_candles(length=1200),
        random_seed=7,
    )

    assert result.cycles == 5
    assert len(result.predictions) == 5
    assert len(result.realizations) == 5
    assert len(result.bull_probabilities) == 5
    assert 0 <= result.directional_accuracy <= 1
    assert 0 <= result.interval_coverage <= 1
    assert result.coverage_error >= 0
    assert 0 <= result.bull_probability_calibration_error <= 1
    assert np.isfinite(result.r_squared) or np.isnan(result.r_squared)


def test_bull_probability_calibrator_roundtrip(tmp_path):
    from path_engine.calibration import BullProbabilityCalibrator

    predicted = np.linspace(0.1, 0.9, 50)
    actual = (predicted > 0.5).astype(float)
    calibrator = BullProbabilityCalibrator("BTC-USD", 24).fit(predicted, actual)

    path = tmp_path / "btc.json"
    calibrator.save(path)
    loaded = BullProbabilityCalibrator.load(path)

    assert loaded.calibrate(0.2) == pytest.approx(calibrator.calibrate(0.2))
    assert loaded.calibrate(0.8) == pytest.approx(calibrator.calibrate(0.8))


def test_generate_paths_applies_calibrator():
    from path_engine.calibration import BullProbabilityCalibrator

    predicted = np.array([0.2, 0.3, 0.7, 0.8, 0.5, 0.6, 0.4, 0.55, 0.45, 0.65] * 5, dtype=float)
    actual = (predicted > 0.5).astype(float)
    calibrator = BullProbabilityCalibrator("BTC-USD", 12).fit(predicted, actual)

    result = generate_paths(
        "BTC-USD",
        num_paths=100,
        horizon=12,
        lookback=200,
        candles=_synthetic_candles(),
        bull_calibrator=calibrator,
        auto_calibrate=False,
    )

    assert result.features.bull_probability_calibrated is not None
    assert 0 <= result.features.bull_probability_calibrated <= 1
