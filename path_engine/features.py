import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "return_1",
    "rolling_volatility",
    "close_zscore",
    "ema_distance",
    "rsi_14",
    "macd_histogram",
    "regime_score",
    "expansion_probability",
    "tail_risk_conf",
    "breakout_conf",
    "high_vol_conf",
    "future_vol",
]

EMA_WINDOW = 20
VOLATILITY_WINDOW = 20
ZSCORE_WINDOW = 20


def _numeric_series(frame: pd.DataFrame, *columns: str, default: float = np.nan) -> pd.Series:
    for column in columns:
        if column in frame.columns:
            return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype=float)


def build_feature_frame(candles: pd.DataFrame) -> pd.DataFrame:
    """Engineer normalized features for similarity search."""
    frame = candles.copy()
    close = _numeric_series(frame, "close")

    frame["return_1"] = close.pct_change()
    frame["rolling_volatility"] = frame["return_1"].rolling(VOLATILITY_WINDOW).std()

    rolling_mean = close.rolling(ZSCORE_WINDOW).mean()
    rolling_std = close.rolling(ZSCORE_WINDOW).std()
    frame["close_zscore"] = (close - rolling_mean) / rolling_std.replace(0, np.nan)

    ema = close.ewm(span=EMA_WINDOW, adjust=False).mean()
    frame["ema_distance"] = (close - ema) / ema.replace(0, np.nan)

    frame["rsi_14"] = _numeric_series(frame, "rsi_14")
    frame["macd_histogram"] = _numeric_series(frame, "macd_hist")
    if frame["macd_histogram"].isna().all():
        macd_line = _numeric_series(frame, "macd", "macd_line")
        macd_signal = _numeric_series(frame, "macd_signal")
        frame["macd_histogram"] = macd_line - macd_signal

    regime_score = _numeric_series(frame, "market_regime_score")
    if regime_score.isna().all():
        regime_change = _numeric_series(frame, "regime_change_conf", "regime_change").fillna(0.0)
        regime_emergence = _numeric_series(frame, "regime_emergence_conf", "regime_emergence").fillna(0.0)
        regime_score = (regime_change + regime_emergence) / 2.0
    frame["regime_score"] = regime_score

    frame["expansion_probability"] = _numeric_series(frame, "expansion_probability", default=0.0).fillna(0.0)
    frame["tail_risk_conf"] = _numeric_series(frame, "tail_risk_conf", "tail_risk", default=0.0).fillna(0.0)
    frame["breakout_conf"] = _numeric_series(frame, "breakout_conf", "breakout", default=0.0).fillna(0.0)
    frame["high_vol_conf"] = _numeric_series(frame, "high_vol_conf", "high_vol", default=0.0).fillna(0.0)
    frame["future_vol"] = _numeric_series(frame, "future_vol", default=0.0).fillna(0.0)

    return frame


def feature_matrix(feature_frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (feature_matrix, valid_row_indices) with NaN rows removed."""
    matrix = feature_frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    valid_rows = np.isfinite(matrix).all(axis=1)
    return matrix[valid_rows], np.flatnonzero(valid_rows)
