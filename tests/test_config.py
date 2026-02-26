"""Unit tests for StrategyConfig intraday defaults."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from strategy.config import StrategyConfig


def test_intraday_defaults():
    config = StrategyConfig()

    assert config.intraday_enabled is False
    assert config.bar_size_minutes == 15
    assert config.signal_timing == "bar_close"
    assert config.execution_delay_bars == 1
    assert config.session_scope == "RTH"
    assert config.timezone == "America/New_York"
    assert config.order_type == "market"
    assert config.max_trades_per_day == 0
    assert config.no_trade_windows == ()
