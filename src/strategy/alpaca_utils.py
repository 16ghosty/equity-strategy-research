"""Alpaca helper utilities for data access."""

from dataclasses import dataclass
import os
import pandas as pd


@dataclass
class AlpacaCredentials:
    api_key: str
    api_secret: str
    base_url: str
    data_feed: str


def load_alpaca_credentials() -> AlpacaCredentials:
    api_key = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
    api_secret = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_API_SECRET")
    base_url = os.getenv("APCA_API_BASE_URL", "https://paper-api.alpaca.markets")
    data_feed = os.getenv("APCA_DATA_FEED", "iex")

    if not api_key or not api_secret:
        raise ValueError(
            "Missing Alpaca credentials. Set APCA_API_KEY_ID and APCA_API_SECRET_KEY."
        )

    return AlpacaCredentials(
        api_key=api_key,
        api_secret=api_secret,
        base_url=base_url,
        data_feed=data_feed,
    )


def build_alpaca_bars_client(creds: AlpacaCredentials):
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    except Exception as exc:
        raise ImportError(
            "alpaca-py is required for Alpaca data. Install with pip install alpaca-py"
        ) from exc

    class AlpacaBarsClient:
        def __init__(self):
            self.client = StockHistoricalDataClient(
                creds.api_key,
                creds.api_secret,
            )

        def _parse_timeframe(self, timeframe: str) -> TimeFrame:
            tf = timeframe.strip().lower()
            if tf.endswith("min"):
                value = int(tf.replace("min", ""))
                return TimeFrame(value, TimeFrameUnit.Minute)  # type: ignore[arg-type]
            if tf.endswith("hour"):
                value = int(tf.replace("hour", ""))
                return TimeFrame(value, TimeFrameUnit.Hour)  # type: ignore[arg-type]
            if tf.endswith("day"):
                value = int(tf.replace("day", ""))
                return TimeFrame(value, TimeFrameUnit.Day)  # type: ignore[arg-type]
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        def get_bars(self, ticker: str, timeframe: str, start: str, end: str):
            request = StockBarsRequest(
                symbol_or_symbols=ticker,
                timeframe=self._parse_timeframe(timeframe),
                start=start,  # type: ignore[arg-type]
                end=end,  # type: ignore[arg-type]
                adjustment="raw",  # type: ignore[arg-type]
                feed=creds.data_feed,  # type: ignore[arg-type]
            )
            bars = self.client.get_stock_bars(request).df  # type: ignore[attr-defined]
            if bars.empty:
                return bars
            if isinstance(bars.index, pd.MultiIndex):
                bars = bars.xs(ticker, level=0)
            return bars

    return AlpacaBarsClient()
