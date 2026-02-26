"""
Backtest engine for the equity strategy.

Orchestrates the daily simulation loop:
1. Universe selection
2. Feature computation
3. Gate evaluation
4. Ranking
5. Portfolio construction
6. Execution with T+1 fills
7. Performance tracking
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from collections import deque
from datetime import date

from .config import StrategyConfig
from .data import DataManager
from .features import FeatureComputer
from .universe import UniverseSelector
from .gates import GateEvaluator
from .rank import RankComputer
from .portfolio import PortfolioConstructor, PortfolioTarget
from .execution import ExecutionModel, ExecutionResult, is_in_no_trade_window


@dataclass
class BacktestState:
    """
    State of the backtest at any point in time.

    Attributes:
        date: Current date
        positions: Dict of ticker -> shares
        cash: Available cash
        portfolio_value: Total portfolio value
        weights: Current portfolio weights
    """

    date: pd.Timestamp
    positions: dict[str, float] = field(default_factory=dict)
    cash: float = 0.0
    portfolio_value: float = 0.0
    weights: dict[str, float] = field(default_factory=dict)

    def copy(self) -> "BacktestState":
        return BacktestState(
            date=self.date,
            positions=self.positions.copy(),
            cash=self.cash,
            portfolio_value=self.portfolio_value,
            weights=self.weights.copy(),
        )


@dataclass
class DailyResult:
    """
    Result for a single day of backtesting.

    Attributes:
        date: The date
        portfolio_value: End-of-day portfolio value
        daily_return: Daily return
        positions: Number of positions
        gross_exposure: Total exposure
        turnover: Turnover from previous day
        costs: Trading costs incurred
        cash: Cash balance
    """

    date: pd.Timestamp
    portfolio_value: float
    daily_return: float
    positions: int
    gross_exposure: float
    turnover: float
    costs: float
    cash: float


@dataclass
class BacktestResults:
    """
    Complete results from a backtest run.

    Attributes:
        daily_results: List of daily results
        trades: DataFrame of all trades
        config: Configuration used
        gate_failures: Gate failure summary
        gate_failure_distances: Gate failure distance summary
        gate_input_missing: Gate input missing summary
    """

    daily_results: list[DailyResult]
    trades: pd.DataFrame
    config: StrategyConfig
    gate_failures: pd.DataFrame
    gate_failure_distances: pd.DataFrame
    gate_input_missing: pd.DataFrame
    weights_history: Optional[pd.DataFrame] = None

    def get_equity_curve(self) -> pd.Series:
        """Get portfolio value over time."""
        return pd.Series({r.date: r.portfolio_value for r in self.daily_results})

    def get_returns(self) -> pd.Series:
        """Get daily returns."""
        return pd.Series({r.date: r.daily_return for r in self.daily_results})

    def get_turnover(self) -> pd.Series:
        """Get daily turnover."""
        return pd.Series({r.date: r.turnover for r in self.daily_results})

    def get_positions_count(self) -> pd.Series:
        """Get number of positions over time."""
        return pd.Series({r.date: r.positions for r in self.daily_results})

    def get_weights_history(self) -> pd.DataFrame:
        """Get historical portfolio weights (dates x tickers)."""
        if self.weights_history is None:
            return pd.DataFrame()
        return self.weights_history.copy()


class Backtester:
    """
    Main backtest engine.

    Runs the daily simulation loop and tracks all results.
    """

    def __init__(self, config: StrategyConfig):
        """
        Initialize the backtester.

        Args:
            config: Strategy configuration
        """
        self.config = config
        self.logger = config.get_logger("backtest")

        # Initialize components
        self.universe_selector = UniverseSelector(config)
        self.gate_evaluator = GateEvaluator(
            liquidity_threshold=config.liquidity_threshold,
            min_price=config.min_price,
            vol_cap=config.vol_cap,
            use_vol_sizing=config.use_vol_sizing,
            regime_ma_days=config.regime_ma_days,
            regime_vol_threshold=config.regime_vol_threshold,
            top_k=config.top_k,
            buffer=config.buffer,
        )
        self.rank_computer = RankComputer(config)
        self.portfolio_constructor = PortfolioConstructor(config)
        self.execution_model = ExecutionModel(config)
        self.rebalance_frequency = config.rebalance_frequency
        self.rebalance_weekday = config.rebalance_weekday
        self.rebalance_weekdays = tuple(config.rebalance_weekdays)
        self._prev_beta_target_stock_exposure: Optional[float] = None

    def _should_rebalance(self, dt: pd.Timestamp) -> bool:
        """Return True if strategy should generate a new signal on this date."""
        if self.rebalance_frequency == "daily":
            return True
        if self.rebalance_frequency == "custom":
            return dt.weekday() in set(self.rebalance_weekdays)
        return dt.weekday() == self.rebalance_weekday

    def _bars_per_day(self) -> int:
        if self.config.session_scope == "EXTENDED":
            return int((24 * 60) / self.config.bar_size_minutes)
        return int(390 / self.config.bar_size_minutes)

    def _is_trade_allowed(self, dt: pd.Timestamp) -> bool:
        if not self.config.intraday_enabled:
            return True
        return not is_in_no_trade_window(
            dt,
            self.config.no_trade_windows,
            self.config.timezone,
        )

    def _randomize_ranks(self, ranks: pd.DataFrame) -> pd.DataFrame:
        """
        Randomize rank ordering for each day while preserving eligible tickers.

        Used for edge robustness checks. A valid strategy should lose alpha under
        this perturbation.
        """
        randomized = ranks.copy() * np.nan
        rng = np.random.default_rng(self.config.randomize_ranks_seed)

        for dt in ranks.index:
            valid = ranks.loc[dt].dropna().index.to_numpy()
            if len(valid) == 0:
                continue
            shuffled = rng.permutation(valid)
            randomized.loc[dt, shuffled] = np.arange(1, len(valid) + 1, dtype=float)

        return randomized

    def _apply_cash_sweep(
        self,
        cash: float,
        date: pd.Timestamp,
        sweep_returns: pd.Series,
        risk_off_regime: bool,
    ) -> float:
        """
        Apply sweep-asset return to positive idle cash.

        During risk-off regime periods, cash can optionally remain as cash.
        """
        if not self.config.cash_sweep_to_benchmark:
            return cash
        if cash <= 0:
            return cash
        if self.config.cash_sweep_risk_off_to_cash and risk_off_regime:
            return cash
        if date not in sweep_returns.index:
            return cash

        ret = sweep_returns.loc[date]
        if pd.isna(ret):
            return cash
        return cash * (1.0 + float(ret))

    def _is_risk_off_regime(
        self,
        benchmark_price: float,
        benchmark_ma: float,
        benchmark_vol: float,
    ) -> bool:
        """Mirror market regime gate logic for cash sweep behavior."""
        if pd.isna(benchmark_price) or pd.isna(benchmark_ma):
            return False
        is_below_ma = benchmark_price < benchmark_ma
        is_high_vol = (
            benchmark_vol > self.config.regime_vol_threshold
            if not pd.isna(benchmark_vol)
            else False
        )
        return bool(is_below_ma or is_high_vol)

    def _apply_no_trade_band(
        self,
        current_weights: dict[str, float],
        target: PortfolioTarget,
    ) -> PortfolioTarget:
        """
        Suppress low-value trades by keeping prior weights for tiny deltas.
        """
        threshold = float(self.config.min_trade_weight_change)
        if threshold <= 0:
            return target

        adjusted: dict[str, float] = {}
        all_tickers = set(current_weights.keys()) | set(target.weights.keys())
        for ticker in all_tickers:
            old_w = float(current_weights.get(ticker, 0.0))
            new_w = float(target.weights.get(ticker, 0.0))
            chosen = old_w if abs(new_w - old_w) < threshold else new_w
            if abs(chosen) > 1e-12:
                adjusted[ticker] = chosen

        gross = sum(abs(w) for w in adjusted.values())
        if gross > self.config.max_gross_exposure and gross > 0:
            scale = self.config.max_gross_exposure / gross
            adjusted = {t: w * scale for t, w in adjusted.items()}
            gross = sum(abs(w) for w in adjusted.values())

        return PortfolioTarget(
            date=target.date,
            weights=adjusted,
            gross_exposure=gross,
            num_positions=len(adjusted),
            turnover=target.turnover,
        )

    def _get_beta_target_for_regime(
        self,
        benchmark_price: float,
        benchmark_ma: float,
        benchmark_vol: float,
    ) -> float:
        """Map market regime to target portfolio beta."""
        if self._is_risk_off_regime(benchmark_price, benchmark_ma, benchmark_vol):
            return float(self.config.beta_target_risk_off)

        risk_on = False
        if not pd.isna(benchmark_price) and not pd.isna(benchmark_ma):
            if benchmark_price >= benchmark_ma:
                if pd.isna(benchmark_vol):
                    risk_on = True
                else:
                    risk_on = benchmark_vol < (0.8 * self.config.regime_vol_threshold)

        if risk_on:
            return float(self.config.beta_target_risk_on)
        return float(self.config.beta_target_neutral)

    def _apply_beta_targeting(
        self,
        target: PortfolioTarget,
        betas: pd.Series,
        benchmark_price: float,
        benchmark_ma: float,
        benchmark_vol: float,
    ) -> PortfolioTarget:
        """
        Scale stock-sleeve exposure so total beta tracks regime targets.

        Residual capital is assumed to follow the benchmark through cash sweep.
        """
        if not self.config.beta_targeting_enabled:
            return target
        if not target.weights:
            self._prev_beta_target_stock_exposure = 0.0
            return target

        stock_exposure = float(sum(target.weights.values()))
        if stock_exposure <= 1e-12:
            self._prev_beta_target_stock_exposure = stock_exposure
            return target

        stock_beta = 0.0
        for ticker, w in target.weights.items():
            beta = betas.get(ticker, 1.0)
            if pd.isna(beta):
                beta = 1.0
            stock_beta += (w / stock_exposure) * float(beta)

        current_port_beta = stock_exposure * stock_beta + (1.0 - stock_exposure)
        beta_target = self._get_beta_target_for_regime(
            benchmark_price=benchmark_price,
            benchmark_ma=benchmark_ma,
            benchmark_vol=benchmark_vol,
        )
        beta_error = beta_target - current_port_beta

        desired_exposure = stock_exposure
        if abs(beta_error) > float(self.config.beta_target_hysteresis):
            denom = stock_beta - 1.0
            if abs(denom) > 1e-8:
                desired_exposure = (beta_target - 1.0) / denom

        desired_exposure = float(
            np.clip(
                desired_exposure,
                self.config.beta_target_stock_min,
                self.config.beta_target_stock_max,
            )
        )

        prev = (
            stock_exposure
            if self._prev_beta_target_stock_exposure is None
            else float(self._prev_beta_target_stock_exposure)
        )
        step = float(self.config.beta_target_step_limit)
        if step > 0:
            delta = desired_exposure - prev
            if abs(delta) > step:
                desired_exposure = prev + np.sign(delta) * step
                desired_exposure = float(
                    np.clip(
                        desired_exposure,
                        self.config.beta_target_stock_min,
                        self.config.beta_target_stock_max,
                    )
                )

        self._prev_beta_target_stock_exposure = desired_exposure

        if stock_exposure <= 1e-12:
            return target

        scale = desired_exposure / stock_exposure
        new_weights = {t: w * scale for t, w in target.weights.items()}
        new_gross = float(sum(abs(w) for w in new_weights.values()))
        return PortfolioTarget(
            date=target.date,
            weights=new_weights,
            gross_exposure=new_gross,
            num_positions=len(new_weights),
            turnover=target.turnover,
        )

    def run(self, data_manager: DataManager) -> BacktestResults:
        """
        Run the backtest.

        Args:
            data_manager: DataManager with loaded data

        Returns:
            BacktestResults with full simulation results
        """
        self.logger.info(
            f"Starting backtest from {self.config.start_date} to {self.config.end_date}"
        )
        self._prev_beta_target_stock_exposure = None

        # Get data
        close_prices = data_manager.get_close_prices()
        open_prices = data_manager.get_open_prices()
        volumes = data_manager.get_volumes()
        high_prices = data_manager.get_high_prices()
        low_prices = data_manager.get_low_prices()
        benchmark_close = data_manager.get_benchmark_close()

        # Initialize feature computer
        feature_computer = FeatureComputer(
            close_prices=close_prices,
            open_prices=open_prices,
            high_prices=high_prices,
            low_prices=low_prices,
            volume=volumes,
        )

        # Compute features
        self.logger.info("Computing features...")
        annualization_factor = 252.0
        vol_lookback = 20
        adv_lookback = 20
        if self.config.intraday_enabled:
            bars_per_day = self._bars_per_day()
            vol_lookback = max(1, self.config.intraday_vol_lookback_days * bars_per_day)
            adv_lookback = max(1, self.config.intraday_adv_lookback_days * bars_per_day)
            annualization_factor = 252.0 * bars_per_day

        volatilities = feature_computer.get_volatility(
            lookback=vol_lookback,
            annualization_factor=annualization_factor,
        )
        avg_dollar_volumes = feature_computer.get_avg_dollar_volume(
            lookback=adv_lookback
        )

        # Compute benchmark features
        benchmark_returns = benchmark_close.pct_change()
        benchmark_vol = benchmark_returns.rolling(vol_lookback).std() * np.sqrt(
            annualization_factor
        )
        regime_ma_lookback = self.config.regime_ma_days
        if self.config.intraday_enabled:
            regime_ma_lookback = max(1, regime_ma_lookback * self._bars_per_day())
        benchmark_ma = benchmark_close.rolling(regime_ma_lookback).mean()
        stock_returns = close_prices.pct_change()
        sweep_price = benchmark_close
        if self.config.cash_sweep_asset == "tbill":
            try:
                sweep_price = data_manager.get_asset_close(
                    self.config.cash_sweep_tbill_ticker
                )
            except Exception as e:
                self.logger.warning(
                    "Failed to load cash sweep T-bill proxy %s (%s). Falling back to benchmark.",
                    self.config.cash_sweep_tbill_ticker,
                    e,
                )
                sweep_price = benchmark_close
        sweep_returns = sweep_price.reindex(close_prices.index).ffill().pct_change()
        rolling_betas = None
        beta_lookback = self.config.beta_lookback_days
        if self.config.intraday_enabled:
            beta_lookback = max(1, beta_lookback * self._bars_per_day())

        if self.config.beta_cap_enabled:
            cov_to_benchmark = stock_returns.rolling(beta_lookback).cov(
                benchmark_returns
            )
            benchmark_var = benchmark_returns.rolling(beta_lookback).var()
            rolling_betas = cov_to_benchmark.div(benchmark_var, axis=0)
            rolling_betas = rolling_betas.replace([np.inf, -np.inf], np.nan)

        # Select universe
        self.logger.info("Selecting universe...")
        if self.config.intraday_enabled:
            daily_close = close_prices.resample("1D").last().dropna(how="all")
            daily_volume = volumes.resample("1D").sum().dropna(how="all")
            universe_df = self.universe_selector.select_universe(
                daily_close, daily_volume, list(close_prices.columns)
            )
        else:
            universe_df = self.universe_selector.select_universe(
                close_prices, volumes, list(close_prices.columns)
            )

        # Compute ranks
        self.logger.info("Computing ranks...")
        ranks_universe_df = universe_df
        if self.config.intraday_enabled:
            daily_universe = universe_df["universe"].copy()
            daily_universe.index = pd.to_datetime(daily_universe.index)
            if daily_universe.index.tz is None:
                daily_universe.index = daily_universe.index.tz_localize(
                    self.config.timezone
                )
            bar_days = close_prices.index.normalize()
            bar_universe = daily_universe.reindex(bar_days, method="ffill")
            bar_universe.index = close_prices.index
            ranks_universe_df = pd.DataFrame({"universe": bar_universe})

        signal_universe_df = ranks_universe_df

        if self.config.intraday_enabled:
            bars_per_day = self._bars_per_day()
            self.rank_computer.lookback = max(
                1, self.config.momentum_lookback * bars_per_day
            )
            self.rank_computer.skip = max(0, self.config.momentum_skip * bars_per_day)

        ranks = self.rank_computer.compute_daily_ranks(close_prices, ranks_universe_df)
        if self.config.randomize_ranks:
            self.logger.warning("Randomizing ranks for robustness stress test.")
            ranks = self._randomize_ranks(ranks)

        # Initialize state
        state_date = pd.Timestamp(self.config.start_date)
        if self.config.intraday_enabled:
            state_date = state_date.tz_localize(self.config.timezone)
        state = BacktestState(
            date=state_date,
            positions={},
            cash=self.config.initial_capital,
            portfolio_value=self.config.initial_capital,
            weights={},
        )

        daily_results = []
        weight_records: list[pd.Series] = []
        trading_dates = close_prices.index.sort_values()
        peak_portfolio_value = self.config.initial_capital
        sector_map = data_manager.get_sector_map()

        # Filter to backtest period and ensure enough warmup
        warmup_days = (
            max(
                self.config.momentum_lookback + self.config.momentum_skip,
                self.config.regime_ma_days,
                self.config.lookback_dollar_vol,
                self.config.intraday_vol_lookback_days,
                self.config.intraday_adv_lookback_days,
            )
            + 10
        )  # Extra buffer
        if self.config.intraday_enabled:
            bars_per_day = self._bars_per_day()
            warmup_days = max(1, warmup_days * bars_per_day) + bars_per_day

        start_idx = warmup_days
        if self.config.start_date and not self.config.auto_start_after_lookback:
            start_date_ts = pd.Timestamp(self.config.start_date)
            if self.config.intraday_enabled:
                start_date_ts = start_date_ts.tz_localize(self.config.timezone)
            start_idx = max(start_idx, (trading_dates >= start_date_ts).argmax())

        end_idx = len(trading_dates)
        if self.config.end_date:
            end_date_ts = pd.Timestamp(self.config.end_date)
            if self.config.intraday_enabled:
                end_date_ts = end_date_ts.tz_localize(self.config.timezone)
            end_mask = trading_dates <= end_date_ts
            if end_mask.any():
                end_idx = end_mask.sum()

        backtest_dates = trading_dates[start_idx:end_idx]

        self.logger.info(f"Backtesting {len(backtest_dates)} days...")

        pending_targets: deque[tuple[PortfolioTarget, int]] = deque()
        prev_portfolio_value = self.config.initial_capital
        trades_by_day: dict[pd.Timestamp, int] = {}

        for i, dt in enumerate(backtest_dates):
            bm_price = (
                benchmark_close.loc[dt] if dt in benchmark_close.index else np.nan
            )
            bm_ma = benchmark_ma.loc[dt] if dt in benchmark_ma.index else np.nan
            bm_vol = benchmark_vol.loc[dt] if dt in benchmark_vol.index else np.nan

            if i > 0:
                risk_off_regime = self._is_risk_off_regime(
                    benchmark_price=bm_price,
                    benchmark_ma=bm_ma,
                    benchmark_vol=bm_vol,
                )
                state.cash = self._apply_cash_sweep(
                    cash=state.cash,
                    date=dt,
                    sweep_returns=sweep_returns,
                    risk_off_regime=risk_off_regime,
                )

            # Update portfolio value using close prices
            position_value = sum(
                shares * close_prices.loc[dt, ticker]
                for ticker, shares in state.positions.items()
                if ticker in close_prices.columns
                and not pd.isna(close_prices.loc[dt, ticker])
            )
            state.portfolio_value = position_value + state.cash
            state.date = dt
            peak_portfolio_value = max(peak_portfolio_value, state.portfolio_value)
            current_drawdown = (
                state.portfolio_value / peak_portfolio_value - 1.0
                if peak_portfolio_value > 0
                else 0.0
            )

            # Calculate daily return
            daily_return = (
                (state.portfolio_value / prev_portfolio_value - 1)
                if prev_portfolio_value > 0
                else 0
            )

            # Execute pending trades from prior signal (bar-delay)
            costs = 0.0
            turnover = 0.0
            executed_target = False
            if pending_targets:
                updated_queue: deque[tuple[PortfolioTarget, int]] = deque()
                while pending_targets:
                    target, remaining = pending_targets.popleft()
                    updated_queue.append((target, remaining - 1))
                pending_targets = updated_queue

            due_target = None
            if pending_targets and pending_targets[0][1] <= 0:
                due_target = pending_targets[0][0]

            execution_allowed = self._is_trade_allowed(dt)
            trade_day = pd.Timestamp(dt.normalize())
            trades_today = trades_by_day.get(trade_day, 0)
            if self.config.max_trades_per_day > 0:
                execution_allowed = execution_allowed and (
                    trades_today < self.config.max_trades_per_day
                )

            if due_target is not None and execution_allowed:
                slippage_multiplier = 1.0
                if (
                    self.config.bad_fills_enabled
                    and dt in benchmark_vol.index
                    and not pd.isna(benchmark_vol.loc[dt])
                    and benchmark_vol.loc[dt] >= self.config.bad_fills_vol_threshold
                ):
                    slippage_multiplier = self.config.bad_fills_multiplier

                # Execute at today's open
                new_positions, exec_result = self.execution_model.execute_rebalance(
                    signal_date=due_target.date,
                    execution_date=dt,
                    current_positions=state.positions,
                    target_weights=due_target.weights,
                    portfolio_value=state.portfolio_value,
                    open_prices=open_prices.loc[dt]
                    if dt in open_prices.index
                    else pd.Series(),
                    slippage_multiplier=slippage_multiplier,
                )

                state.positions = new_positions
                costs = exec_result.total_cost
                # Trade principal must move through cash; slippage is already
                # embedded in execution prices and therefore in net cash flow.
                state.cash += exec_result.net_cash_flow

                # Compute turnover
                turnover = self.portfolio_constructor.compute_turnover(
                    state.weights, due_target.weights
                )
                state.weights = due_target.weights
                executed_target = True
                if pending_targets:
                    pending_targets.popleft()
                trades_by_day[trade_day] = trades_today + exec_result.num_trades

            # Generate signal for tomorrow (use today's close)
            universe = (
                signal_universe_df.loc[dt, "universe"]
                if dt in signal_universe_df.index
                else []
            )

            should_rebalance = self._should_rebalance(dt)
            should_evaluate_signals = (
                should_rebalance or self.config.evaluate_exits_daily
            )
            allow_new_entries = should_rebalance or (
                not self.config.entries_on_rebalance_only
            )
            if due_target is not None and not executed_target:
                should_evaluate_signals = False

            if len(universe) > 0 and should_evaluate_signals and execution_allowed:
                # Get features for today
                prices_today = close_prices.loc[dt]
                vols_today = (
                    volatilities.loc[dt] if dt in volatilities.index else pd.Series()
                )
                advs_today = (
                    avg_dollar_volumes.loc[dt]
                    if dt in avg_dollar_volumes.index
                    else pd.Series()
                )
                ranks_today = ranks.loc[dt] if dt in ranks.index else pd.Series()
                betas_today = (
                    rolling_betas.loc[dt]
                    if rolling_betas is not None and dt in rolling_betas.index
                    else pd.Series(dtype=float)
                )

                # Evaluate gates
                gate_results = self.gate_evaluator.evaluate_universe(
                    date=dt,
                    universe=universe,
                    avg_dollar_volumes=advs_today,
                    prices=prices_today,
                    volatilities=vols_today,
                    ranks=ranks_today,
                    current_holdings=set(state.positions.keys()),
                    benchmark_price=bm_price,
                    benchmark_ma=bm_ma,
                    benchmark_vol=bm_vol,
                )

                # Get regime scale
                regime_scale = 1.0
                for gr in gate_results.values():
                    if "regime" in gr.results:
                        regime_scale = gr.results["regime"].scale
                        break

                # Construct target portfolio
                pending_target = self.portfolio_constructor.construct_portfolio(
                    date=dt,
                    ranks=ranks_today,
                    gate_results=gate_results,
                    current_holdings=set(state.positions.keys()),
                    allow_new_entries=allow_new_entries,
                    volatilities=vols_today,
                    regime_scale=regime_scale,
                    betas=betas_today,
                    sector_map=sector_map,
                    current_drawdown=current_drawdown,
                )
                pending_target = self._apply_no_trade_band(
                    current_weights=state.weights,
                    target=pending_target,
                )
                pending_target = self._apply_beta_targeting(
                    target=pending_target,
                    betas=betas_today,
                    benchmark_price=bm_price,
                    benchmark_ma=bm_ma,
                    benchmark_vol=bm_vol,
                )
                delay_bars = (
                    self.config.execution_delay_bars
                    if self.config.intraday_enabled
                    else self.config.execution_delay
                )
                pending_targets.append((pending_target, delay_bars))
            else:
                pending_target = None

            weight_records.append(pd.Series(state.weights, name=dt, dtype=float))

            # Record daily result
            gross_exposure = sum(abs(w) for w in state.weights.values())

            daily_results.append(
                DailyResult(
                    date=dt,
                    portfolio_value=state.portfolio_value,
                    daily_return=daily_return,
                    positions=len(state.positions),
                    gross_exposure=gross_exposure,
                    turnover=turnover,
                    costs=costs,
                    cash=state.cash,
                )
            )

            prev_portfolio_value = state.portfolio_value

        self.logger.info(
            f"Backtest complete. Final portfolio value: ${state.portfolio_value:,.2f}"
        )

        weights_history = pd.DataFrame(weight_records).fillna(0.0)
        if not weights_history.empty:
            weights_history.index = pd.to_datetime(weights_history.index)

        return BacktestResults(
            daily_results=daily_results,
            trades=self.execution_model.get_trades_ledger(),
            config=self.config,
            gate_failures=self.gate_evaluator.get_failure_summary(),
            gate_failure_distances=self.gate_evaluator.get_failure_distance_summary(),
            gate_input_missing=self.gate_evaluator.get_input_missing_summary(),
            weights_history=weights_history,
        )
