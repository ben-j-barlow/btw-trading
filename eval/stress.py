"""Stress & regime testing, plus cost sensitivity.

Three lenses on robustness:
  * regime slices    -- relabel the history into bull / bear / chop sub-periods and
                        evaluate each, so a single benign regime can't carry the result.
  * crash injection  -- splice a sharp drawdown (and optional flash-crash spike) into the
                        path to see how the grid behaves when inventory piles up fast.
  * cost sensitivity -- sweep fee_rate / slippage to find the breakeven cost level.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl

from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig


def label_regimes(df: pl.DataFrame, window: int = 60 * 12) -> pl.DataFrame:
    """Tag each bar bull/bear/chop by the sign/strength of a rolling return."""
    roll_ret = (df["close"] / df["close"].shift(window) - 1.0).fill_null(0.0)
    regime = (
        pl.when(roll_ret > 0.03)
        .then(pl.lit("bull"))
        .when(roll_ret < -0.03)
        .then(pl.lit("bear"))
        .otherwise(pl.lit("chop"))
    )
    return df.with_columns(roll_ret.alias("roll_ret")).with_columns(regime.alias("regime"))


def evaluate_regimes(df: pl.DataFrame, config: GridConfig) -> pl.DataFrame:
    """Run the strategy within each labelled regime slice."""
    tagged = label_regimes(df)
    records = []
    for regime in ("bull", "bear", "chop"):
        sub = tagged.filter(pl.col("regime") == regime).drop("regime", "roll_ret")
        if sub.height < config.vol_window_mins + 2:
            continue
        res = run_backtest(sub, config)
        m = compute_metrics(res.state_log, res.trade_log, sub, config)
        records.append(
            {
                "regime": regime,
                "n_bars": sub.height,
                "total_return_pct": m["total_return_pct"],
                "buy_hold_return_pct": m["buy_hold_return_pct"],
                "max_drawdown_pct": m["max_drawdown_pct"],
            }
        )
    return pl.DataFrame(records)


def inject_crash(
    df: pl.DataFrame, at_frac: float = 0.5, depth: float = 0.3, over_mins: int = 120
) -> pl.DataFrame:
    """Splice a ``depth`` drawdown over ``over_mins`` starting at ``at_frac`` of the path."""
    closes = df["close"].to_numpy().copy()
    n = len(closes)
    start = int(n * at_frac)
    end = min(start + over_mins, n)
    ramp = np.linspace(0.0, depth, end - start)
    closes[start:end] *= (1.0 - ramp)
    closes[end:] *= (1.0 - depth)
    open_ = np.empty_like(closes)
    open_[0] = closes[0]
    open_[1:] = closes[:-1]
    return df.with_columns(
        pl.Series("open", open_),
        pl.Series("high", np.maximum(open_, closes) * 1.0005),
        pl.Series("low", np.minimum(open_, closes) * 0.9995),
        pl.Series("close", closes),
    )


def cost_sensitivity(
    df: pl.DataFrame,
    config: GridConfig,
    fee_rates: list[float] | None = None,
) -> pl.DataFrame:
    """Sweep fee_rate to locate the cost level where the edge disappears."""
    fee_rates = fee_rates or [0.0, 0.0005, 0.001, 0.002, 0.004]
    records = []
    for fee in fee_rates:
        cfg = replace(config, fee_rate=fee)
        res = run_backtest(df, cfg)
        m = compute_metrics(res.state_log, res.trade_log, df, cfg)
        records.append(
            {
                "fee_rate": fee,
                "total_return_pct": m["total_return_pct"],
                "buy_hold_return_pct": m["buy_hold_return_pct"],
                "excess_return_pct": m["excess_return_pct"],
                "total_fees_usd": m["total_fees_usd"],
                "n_round_trips": m["n_round_trips"],
            }
        )
    return pl.DataFrame(records)


def breakeven_fee(
    df: pl.DataFrame,
    config: GridConfig,
    fee_rates: list[float] | None = None,
) -> float:
    """Fee level at which excess return (vs buy-and-hold) crosses zero.

    Returns ``inf`` if the edge survives every tested fee, ``0.0`` if it's already gone at
    the lowest fee, else a linear interpolation of the zero-crossing between bracketing fees.
    Higher is safer: it is the cost head-room above the fee you actually pay.
    """
    fee_rates = sorted(fee_rates or [0.0, 0.0005, 0.001, 0.002, 0.004])
    table = cost_sensitivity(df, config, fee_rates=fee_rates).sort("fee_rate")
    fees = table["fee_rate"].to_list()
    excess = table["excess_return_pct"].to_list()
    if excess[0] <= 0:
        return 0.0
    for i in range(1, len(fees)):
        if excess[i] <= 0:
            # Linear interpolation between the last profitable and first unprofitable fee.
            f0, f1, e0, e1 = fees[i - 1], fees[i], excess[i - 1], excess[i]
            return float(f0 + (f1 - f0) * e0 / (e0 - e1))
    return float("inf")
