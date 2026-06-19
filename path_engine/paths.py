import numpy as np


def return_paths_to_prices(start_price: float, return_paths: np.ndarray) -> np.ndarray:
    return start_price * np.cumprod(1 + return_paths, axis=1)


def returns_from_closes(closes: np.ndarray) -> np.ndarray:
    return np.diff(closes) / closes[:-1]
