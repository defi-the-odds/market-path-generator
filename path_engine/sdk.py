from typing import Any

import numpy as np
import pandas as pd

from path_engine.calibration import BullProbabilityCalibrator, load_calibrator_if_exists
from path_engine.dto_client import DefiTheOddsClient
from path_engine.engines.base import PathEngine, extract_path_features
from path_engine.engines.bootstrap import BootstrapEngine
from path_engine.features import build_feature_frame
from path_engine.models import PathFeatures, PathResult
from path_engine.validators import validate_ticker as _validate_ticker

DEFAULT_ENGINE = BootstrapEngine()
DEFAULT_CANDLE_COUNT = 8000


def _resolve_engine(engine: PathEngine | None) -> PathEngine:
    return engine or DEFAULT_ENGINE


def _fetch_candles(
    ticker: str,
    lookback: int,
    horizon: int,
    client: DefiTheOddsClient | None,
    candles: pd.DataFrame | None,
) -> pd.DataFrame:
    if candles is not None:
        return candles.copy()

    dto_client = client or DefiTheOddsClient()
    candle_count = max(lookback + horizon + 500, DEFAULT_CANDLE_COUNT)
    return dto_client.fetch_candles(ticker, candle_count)


def _latest_dto_breakout_signal(candles: pd.DataFrame) -> float:
    feature_frame = build_feature_frame(candles)
    if "breakout_conf" not in feature_frame.columns:
        return 0.0
    latest = feature_frame["breakout_conf"].iloc[-1]
    return float(latest) if np.isfinite(latest) else 0.0


def _resolve_bull_calibrator(
    ticker: str,
    horizon: int,
    bull_calibrator: BullProbabilityCalibrator | None,
    auto_calibrate: bool,
) -> BullProbabilityCalibrator | None:
    if bull_calibrator is not None:
        return bull_calibrator
    if auto_calibrate:
        return load_calibrator_if_exists(ticker, horizon)
    return None


def generate_raw_paths(
    ticker: str,
    num_paths: int = 500,
    horizon: int = 24,
    lookback: int = 500,
    *,
    engine: PathEngine | None = None,
    client: DefiTheOddsClient | None = None,
    candles: pd.DataFrame | None = None,
) -> np.ndarray:
    _validate_ticker(ticker)

    market_data = _fetch_candles(ticker, lookback, horizon, client, candles)
    return _resolve_engine(engine).generate(market_data, num_paths, horizon, lookback)


def _bootstrap_neighbor_features(path_engine: PathEngine) -> tuple[np.ndarray | None, np.ndarray | None]:
    if isinstance(path_engine, BootstrapEngine):
        return path_engine.last_neighbor_weights, path_engine.last_neighbor_cumulative_returns
    return None, None


def generate_features(
    ticker: str,
    num_paths: int = 500,
    horizon: int = 24,
    lookback: int = 500,
    *,
    engine: PathEngine | None = None,
    client: DefiTheOddsClient | None = None,
    candles: pd.DataFrame | None = None,
    paths: np.ndarray | None = None,
    bull_calibrator: BullProbabilityCalibrator | None = None,
    auto_calibrate: bool = True,
) -> PathFeatures:
    _validate_ticker(ticker)

    market_data = _fetch_candles(ticker, lookback, horizon, client, candles)
    path_engine = _resolve_engine(engine)
    if paths is None:
        paths = path_engine.generate(market_data, num_paths, horizon, lookback)
    calibrator = _resolve_bull_calibrator(ticker, horizon, bull_calibrator, auto_calibrate)
    dto_breakout_signal = _latest_dto_breakout_signal(market_data)
    neighbor_weights, neighbor_cumulative_returns = _bootstrap_neighbor_features(path_engine)
    return extract_path_features(
        paths,
        dto_breakout_signal,
        bull_calibrator=calibrator,
        neighbor_weights=neighbor_weights,
        neighbor_cumulative_returns=neighbor_cumulative_returns,
    )


def generate_paths(
    ticker: str,
    num_paths: int = 500,
    horizon: int = 24,
    lookback: int = 500,
    *,
    engine: PathEngine | None = None,
    client: DefiTheOddsClient | None = None,
    candles: pd.DataFrame | None = None,
    bull_calibrator: BullProbabilityCalibrator | None = None,
    auto_calibrate: bool = True,
) -> PathResult:
    """Primary SDK entry point — returns simulated paths and derived features."""
    _validate_ticker(ticker)

    market_data = _fetch_candles(ticker, lookback, horizon, client, candles)
    path_engine = _resolve_engine(engine)
    paths = path_engine.generate(market_data, num_paths, horizon, lookback)
    calibrator = _resolve_bull_calibrator(ticker, horizon, bull_calibrator, auto_calibrate)
    dto_breakout_signal = _latest_dto_breakout_signal(market_data)
    neighbor_weights, neighbor_cumulative_returns = _bootstrap_neighbor_features(path_engine)
    features = extract_path_features(
        paths,
        dto_breakout_signal,
        bull_calibrator=calibrator,
        neighbor_weights=neighbor_weights,
        neighbor_cumulative_returns=neighbor_cumulative_returns,
    )

    metadata: dict[str, Any] = {
        "engine": path_engine.__class__.__name__,
        "candle_count": len(market_data),
    }

    return PathResult(
        ticker=ticker,
        paths=paths,
        features=features,
        horizon=horizon,
        num_paths=num_paths,
        metadata=metadata,
    )
