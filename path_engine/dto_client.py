import os
from typing import Any

import pandas as pd
import requests

from path_engine.env import load_dotenv
from path_engine.models import SUPPORTED_TICKERS

DEFAULT_BASE_URL = "https://api.defitheodds.xyz"
DEFAULT_TIMEFRAME = "hourly"


class DefiTheOddsClient:
    """Stateless HTTP client for DefiTheOdds candle data."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeframe: str | None = None,
    ):
        if api_key is None:
            load_dotenv()
        self.api_key = api_key or os.environ.get("DEFITHEODDS_API_KEY", "")
        self.base_url = (base_url or os.environ.get("DEFITHEODDS_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.timeframe = timeframe or os.environ.get("DEFITHEODDS_TIMEFRAME", DEFAULT_TIMEFRAME)

    def fetch_candles(self, ticker: str, candle_count: int) -> pd.DataFrame:
        if ticker not in SUPPORTED_TICKERS:
            raise ValueError(f"Unsupported ticker {ticker!r}. Use one of {SUPPORTED_TICKERS}.")
        if not self.api_key:
            raise ValueError("DEFITHEODDS_API_KEY is required.")

        url = f"{self.base_url}/v1/{self.timeframe}/{ticker}/{candle_count}"
        response = requests.get(url, headers={"x-api-key": self.api_key}, timeout=90)
        response.raise_for_status()

        payload = response.json()
        rows: list[dict[str, Any]] = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not rows:
            raise ValueError(f"No candle data returned for {ticker}.")

        frame = pd.DataFrame(rows)
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        return frame.sort_values("datetime").reset_index(drop=True)
