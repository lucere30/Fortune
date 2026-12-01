"""Typed configuration schema.

Every tunable knob of the framework lives here. All models use ``extra="forbid"`` so a
typo in a YAML file fails loudly instead of being silently ignored.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- data
class SyntheticConfig(_Base):
    """Synthetic market generator (used for tests / demos / when no data source is reachable)."""

    n_assets: int = Field(200, ge=1)
    n_bars: int = Field(1500, ge=10)
    seed: int = 7
    start: str = "2015-01-02"
    annual_drift: float = 0.06
    annual_vol: float = 0.25
    n_factors: int = Field(3, ge=0)
    factor_vol: float = 0.12
    momentum_strength: float = Field(0.0, description="Injected autocorrelation (0 = pure random walk)")
    listing_prob: float = Field(0.1, ge=0, le=1, description="Share of assets that list after the start")
    delisting_prob: float = Field(0.1, ge=0, le=1, description="Share of assets that delist before the end")
    minute_bars_per_day: int = Field(390, ge=1)
    cointegrated_pairs: int = Field(0, ge=0, description="Number of synthetic cointegrated pairs to embed")
    st_prob: float = Field(0.03, ge=0, le=1, description="(cn) share of assets flagged ST during part of the sample")
    suspend_prob: float = Field(0.002, ge=0, le=1, description="(cn) per-bar probability of a suspension day")


class DataConfig(_Base):
    market: Literal["us", "cn"] = Field("us", description="us = US equities, cn = China A-shares (T+1, price limits, stamp duty, 100-share lots)")
    source: Literal["synthetic", "parquet", "yfinance", "alpaca", "csv", "akshare", "baostock"] = "synthetic"
    root: str = "data"
    cache_dir: str = "cache"
    use_cache: bool = True
    freq: str = Field("1d", description="Primary bar frequency the engine runs on: 1d, 1h, 30m, 15m, 5m, 1m")
    extra_freqs: list[str] = Field(default_factory=list, description="Additional frequencies loaded for mixed-frequency strategies")
    extra_symbols: list[str] | None = Field(None, description="Symbol subset for extra (intraday) frequencies; None = same as primary")
    symbols: list[str] | None = None
    symbols_file: str | None = Field(None, description="Text/CSV file with one symbol per line (first column)")
    start: str | None = None
    end: str | None = None
    fields: list[str] = Field(default_factory=lambda: ["open", "high", "low", "close", "volume"])
    dtype: Literal["float64", "float32"] = "float64"
    session: Literal["regular", "extended"] = "regular"
    csv_path: str | None = Field(None, description="For source=csv: long-format file with symbol,ts,open,high,low,close,volume")
    alpaca_feed: Literal["sip", "iex"] = "sip"
    adjustment: Literal["raw", "split", "dividend", "all"] = "all"
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)


class UniverseConfig(_Base):
    membership_file: str | None = Field(
        None, description="Point-in-time membership CSV: symbol,start,end (end blank = still a member). Removes survivorship bias."
    )
    min_price: float = Field(0.0, ge=0)
    max_price: float | None = None
    min_dollar_volume: float = Field(0.0, ge=0, description="Minimum rolling average dollar volume")
    dollar_volume_window: int = Field(20, ge=1)
    min_history: int = Field(0, ge=0, description="Bars of history required after listing before an asset is eligible")
    top_n_liquid: int | None = Field(None, ge=1, description="Keep only the N most liquid assets at each bar")
    warn_survivorship: bool = True
    exclude_st: bool = Field(False, description="(cn) drop ST / *ST stocks while flagged (needs an is_st field)")


# --------------------------------------------------------------------------- strategy
class StrategyConfig(_Base):
    name: str = Field(..., description="Registered strategy name or 'package.module:ClassName'")
    params: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- portfolio
class PortfolioConfig(_Base):
    scheme: Literal["passthrough", "top_k", "quantile", "rank", "zscore"] = Field(
        "passthrough", description="How strategy output becomes weights. passthrough = strategy already emits weights"
    )
    long_k: int = Field(20, ge=0)
    short_k: int = Field(0, ge=0)
    quantile: float = Field(0.1, gt=0, le=0.5)
    long_only: bool = True
    weighting: Literal["equal", "score", "inverse_vol"] = "equal"
    vol_lookback: int = Field(20, ge=2)
    gross_leverage: float = Field(1.0, ge=0)
    long_gross: float | None = Field(None, description="Override long-side gross (default gross*(1+net)/2 or gross if long_only)")
    short_gross: float | None = None
    net_exposure: float = Field(0.0, description="Target net exposure for long/short books")
    max_weight: float = Field(1.0, gt=0, description="Per-asset absolute weight cap")
    normalize_passthrough: bool = Field(False, description="Rescale passthrough weights so gross == gross_leverage when it exceeds it")
    vol_target: float | None = Field(None, gt=0, description="Annualized portfolio volatility target (None = off)")
    vol_target_lookback: int = Field(60, ge=5)
    vol_target_max_leverage: float = Field(2.0, gt=0)
    rebalance: str = Field("1", description="Integer N = every N bars, or calendar: 'D', 'W', 'M', 'Q'")
    rebalance_offset: int = Field(0, ge=0)
    smoothing_halflife: float = Field(0.0, ge=0, description="EMA half-life (bars) applied to target weights; 0 = off")


# --------------------------------------------------------------------------- execution
class ExecutionConfig(_Base):
    price: Literal["open", "close"] = Field("open", description="Execution price field of the fill bar")
    delay: int = Field(1, ge=0, description="Bars between signal bar and fill bar. delay=0 with price=close fills at the signal bar close (look-ahead risk)")
    commission_bps: float = Field(0.0, ge=0)
    commission_per_share: float = Field(0.0, ge=0)
    min_commission: float = Field(0.0, ge=0)
    slippage_bps: float = Field(1.0, ge=0)
    impact_coef: float = Field(0.0, ge=0, description="Square-root impact: coef * daily_vol * sqrt(qty / bar_volume)")
    max_participation: float | None = Field(None, gt=0, le=1, description="Cap |qty| at this fraction of the previous bar's volume")
    rebalance_threshold: float = Field(0.0, ge=0, description="Skip *resizing* trades whose |delta weight| is below this (entries/exits always trade)")
    min_trade_value: float = Field(0.0, ge=0)
    fractional: bool = True
    lot_size: float = Field(1.0, gt=0)
    allow_short: bool = True
    borrow_bps_annual: float = Field(0.0, ge=0)
    cash_rate_annual: float = 0.0
    margin_rate_annual: float = 0.0
    close_on_delist: bool = True
    # ---- market rules (None = market default: on for cn, off for us) ----
    t_plus_one: bool | None = Field(None, description="Shares bought today cannot be sold until the next session")
    price_limits: bool | None = Field(None, description="No buys at limit-up / no sells at limit-down, no trades while suspended")
    sell_tax_bps: float | None = Field(None, ge=0, description="Sell-side tax in bps; None = market schedule (cn stamp duty 10 -> 5 bps from 2023-08-28)")
    transfer_fee_bps: float | None = Field(None, ge=0, description="Two-sided fee in bps; None = market schedule (cn 0.2 -> 0.1 bps from 2022-04-29)")


# --------------------------------------------------------------------------- backtest
class BacktestConfig(_Base):
    init_cash: float = Field(1_000_000.0, gt=0)
    engine: Literal["shares", "weights"] = Field(
        "shares", description="shares = full share/cash accounting; weights = fast return-based approximation (for huge sweeps)"
    )
    start: str | None = Field(None, description="Evaluation start (data before it is used as warm-up)")
    end: str | None = None
    bars_per_year: float | None = Field(None, description="Override annualization factor (auto from freq)")
    risk_free: float = 0.0
    benchmark: str | None = Field(None, description="Symbol in the panel used as benchmark")
    record_positions: bool = True
    record_trades: bool = True
    max_trades: int = Field(5_000_000, ge=1)


# --------------------------------------------------------------------------- optimization
class ParamSpec(_Base):
    type: Literal["int", "float", "categorical", "bool"]
    low: float | None = None
    high: float | None = None
    step: float | None = None
    log: bool = False
    choices: list[Any] | None = None

    @model_validator(mode="after")
    def _check(self) -> "ParamSpec":
        if self.type in ("int", "float"):
            if self.low is None or self.high is None:
                raise ValueError("int/float params need low and high")
            if self.low > self.high:
                raise ValueError("low must be <= high")
        if self.type == "categorical" and not self.choices:
            raise ValueError("categorical params need choices")
        return self


class Constraint(_Base):
    min: float | None = None
    max: float | None = None


class OptimizeConfig(_Base):
    method: Literal["grid", "random", "optuna"] = "grid"
    space: dict[str, ParamSpec] = Field(default_factory=dict, description="Dotted config path -> search spec")
    objective: str | list[str] = "sharpe"
    direction: Literal["maximize", "minimize"] | list[Literal["maximize", "minimize"]] = "maximize"
    constraints: dict[str, Constraint] = Field(default_factory=dict)
    n_trials: int = Field(100, ge=1)
    grid_points: int = Field(10, ge=2, description="Points per float dim when grid has no step")
    n_jobs: int = Field(-1, description="-1 = all cores")
    seed: int = 42
    sampler: Literal["tpe", "cmaes", "random", "nsga2", "qmc"] = "tpe"
    batch_size: int | None = Field(None, description="Optuna ask/tell batch size (default n_jobs)")
    select: Literal["best", "neighborhood"] = Field("best", description="neighborhood = best average of k nearest neighbours (robust)")
    neighborhood_k: int = Field(5, ge=1)
    store_returns: bool = Field(True, description="Keep per-trial return series (needed for DSR / PBO)")
    pbo_splits: int = Field(16, ge=2, description="CSCV partitions for PBO (even)")
    top_n_report: int = 20

    @field_validator("pbo_splits")
    @classmethod
    def _even(cls, v: int) -> int:
        if v % 2:
            raise ValueError("pbo_splits must be even")
        return v


class WalkForwardConfig(_Base):
    train_bars: int = Field(504, ge=10)
    test_bars: int = Field(126, ge=1)
    step_bars: int | None = Field(None, description="Default = test_bars")
    anchored: bool = Field(False, description="Expanding (anchored) train window")
    min_folds: int = 1


# --------------------------------------------------------------------------- paper / live
class PaperConfig(_Base):
    broker: Literal["sim", "alpaca"] = "sim"
    feed: Literal["replay", "alpaca", "akshare", "baostock"] = "replay"
    replay_pace_seconds: float = Field(0.0, ge=0, description="Pause between replayed bars (to watch a replay live in the UI)")
    lookback_bars: int = Field(300, ge=10, description="History window kept in memory for signal computation")
    poll_seconds: float = Field(60.0, gt=0)
    replay_start: str | None = None
    replay_end: str | None = None
    allow_live: bool = Field(False, description="Must be true AND env FORTUNE_ALLOW_LIVE=1 to use a live (non-paper) endpoint")
    alpaca_paper_url: str = "https://paper-api.alpaca.markets"
    alpaca_live_url: str = "https://api.alpaca.markets"
    alpaca_data_url: str = "https://data.alpaca.markets"
    order_type: Literal["market", "limit"] = "market"
    limit_offset_bps: float = 5.0
    time_in_force: Literal["day", "gtc", "opg", "cls", "ioc", "fok"] = "day"
    state_dir: str = "runs/paper"
    max_order_value: float | None = Field(None, gt=0, description="Safety cap per order (notional)")
    dry_run: bool = Field(False, description="Plan orders but never send them")


class ReportConfig(_Base):
    out_dir: str = "runs"
    name: str | None = None
    html: bool = True
    save_positions: bool = False
    save_trades: bool = True


# --------------------------------------------------------------------------- root
# Typical retail A-share terms: commission is broker-negotiated (2.5 bps with a 5 CNY minimum is common;
# set yours), whole 100-share lots, and no short selling (margin short selling is not modelled).
CN_EXECUTION_DEFAULTS = {"fractional": False, "lot_size": 100.0, "allow_short": False,
                         "commission_bps": 2.5, "min_commission": 5.0, "commission_per_share": 0.0}


class Config(_Base):
    data: DataConfig = Field(default_factory=DataConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    strategy: StrategyConfig
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    optimize: OptimizeConfig = Field(default_factory=OptimizeConfig)
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)

    @model_validator(mode="after")
    def _market_defaults(self) -> "Config":
        """A-share defaults for fields the user did not set explicitly."""
        if self.data.market == "cn":
            ex = self.execution
            for k, v in CN_EXECUTION_DEFAULTS.items():
                if k not in ex.model_fields_set:
                    setattr(ex, k, v)
        return self

    @model_validator(mode="after")
    def _space_paths(self) -> "Config":
        for path in self.optimize.space:
            root = path.split(".", 1)[0]
            if root in ("data", "optimize", "walk_forward", "paper", "report"):
                raise ValueError(f"search space path '{path}' is not tunable (section '{root}' is fixed per run)")
        return self
