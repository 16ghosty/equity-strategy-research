"""Unit tests for AlpacaProvider bar normalization."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from strategy.config import StrategyConfig
from strategy.data import AlpacaProvider


def test_normalize_intraday_bars_rth_filters_and_renames(tmp_path):
    config = StrategyConfig(
        ticker_file=tmp_path / "tickers.txt",
        data_cache_dir=tmp_path / "cache",
        intraday_enabled=True,
        session_scope="RTH",
        timezone="America/New_York",
    )
    config.ticker_file.write_text("AAPL\n")

    provider = AlpacaProvider(config, bars_client=None)

    idx = pd.to_datetime(
        [
            "2024-01-15 09:15",
            "2024-01-15 09:30",
            "2024-01-15 15:45",
            "2024-01-15 16:00",
        ]
    )
    bars = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [101.0, 102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [100.5, 101.5, 102.5, 103.5],
            "volume": [1000, 1100, 1200, 1300],
        },
        index=idx,
    )

    normalized = provider._normalize_intraday_bars(bars)

    assert list(normalized.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert normalized.index.tz is not None
    tz = normalized.index.tz
    tz_name = tz.key if hasattr(tz, "key") else str(tz)
    assert tz_name == "America/New_York"
    assert len(normalized) == 2
    assert normalized.index[0].strftime("%H:%M") == "09:30"
    assert normalized.index[1].strftime("%H:%M") == "15:45"
