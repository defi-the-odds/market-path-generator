from path_engine.models import SUPPORTED_TICKERS


def validate_ticker(ticker: str) -> None:
    if ticker not in SUPPORTED_TICKERS:
        raise ValueError(f"Unsupported ticker {ticker!r}. Use one of {SUPPORTED_TICKERS}.")
