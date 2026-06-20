"""Performance metrics computed from the backtest logs.

All return/risk stats are derived from the equity curve in ``state_log`` (cash + BTC
marked to market), resampled to hourly for the Sharpe ratio so the figure is comparable
across runs of different length.
"""

from __future__ import annotations

import math

import polars as pl

from config import GridConfig

_HOURS_PER_YEAR = 365.0 * 24.0


def _max_drawdown_pct(equity: pl.Series) -> float:
    """Largest peak-to-trough decline of the equity curve, as a positive percentage."""
    if equity.is_empty():
        return 0.0
    running_max = equity.cum_max()
    drawdown = (equity - running_max) / running_max
    return float(-drawdown.min() * 100.0)


def _hourly_returns(state_log: pl.DataFrame) -> pl.Series:
    """Equity resampled to hourly buckets -> simple returns."""
    hourly = (
        state_log.select("timestamp", "equity")
        .group_by_dynamic("timestamp", every="1h")
        .agg(pl.col("equity").last())
        .sort("timestamp")
    )
    return hourly["equity"].pct_change().drop_nulls()


def annualised_sharpe(returns: pl.Series, periods_per_year: float = _HOURS_PER_YEAR) -> float:
    """Annualised Sharpe from a periodic return series (risk-free = 0)."""
    if returns.len() < 2:
        return 0.0
    mean = float(returns.mean())
    std = float(returns.std(ddof=1))
    if std == 0 or math.isnan(std):
        return 0.0
    return (mean / std) * math.sqrt(periods_per_year)


def compute_metrics(
    state_log: pl.DataFrame,
    trade_log: pl.DataFrame,
    df: pl.DataFrame,
    config: GridConfig,
) -> dict:
    """Compute the full metrics dict from logs (see plan for definitions)."""
    equity = state_log["equity"]
    start_equity = float(equity[0])
    end_equity = float(equity[-1])
    total_return_pct = (end_equity / start_equity - 1.0) * 100.0

    # Buy-and-hold benchmark over the same window.
    p_start = float(df["close"][0])
    p_end = float(df["close"][-1])
    bh_return_pct = (p_end / p_start - 1.0) * 100.0

    # Round-trip stats from the sell-side trade rows.
    sells = trade_log.filter(pl.col("side") == "sell")
    n_round_trips = sells.height

    # True FIFO holding time, qty-weighted across closed round-trips (recorded per sell).
    avg_holding_mins = 0.0
    if sells.height and "holding_mins" in sells.columns:
        weighted = (sells["holding_mins"] * sells["qty"]).sum()
        total_qty = sells["qty"].sum()
        avg_holding_mins = float(weighted / total_qty) if total_qty else 0.0

    # Inventory utilisation: avg |BTC| / max deployable BTC (all cash at start price).
    max_btc = config.total_cash / p_start
    inv_util = float(state_log["btc"].abs().mean() / max_btc) if max_btc else 0.0

    return {
        "total_return_pct": total_return_pct,
        "buy_hold_return_pct": bh_return_pct,
        "excess_return_pct": total_return_pct - bh_return_pct,
        "annualised_sharpe": annualised_sharpe(_hourly_returns(state_log)),
        "max_drawdown_pct": _max_drawdown_pct(equity),
        "total_fees_usd": float(state_log["fees_paid"][-1]),
        "realised_pnl_usd": float(state_log["realised_pnl"][-1]),
        "n_round_trips": int(n_round_trips),
        "avg_holding_mins": avg_holding_mins,
        "fill_rate": None,  # filled in by caller (lives on the order book)
        "inventory_utilisation": inv_util,
        "end_equity_usd": end_equity,
    }
