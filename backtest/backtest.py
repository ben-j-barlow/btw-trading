"""Backtest runner: wire vol estimation + engine over a full OHLCV frame."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from config import GridConfig
from core.vol import rolling_realised_vol
from engine.engine import Engine


@dataclass
class BacktestResult:
    state_log: pl.DataFrame
    trade_log: pl.DataFrame
    fill_rate: float
    n_placed: int
    n_filled: int


def run_backtest(df: pl.DataFrame, config: GridConfig) -> BacktestResult:
    """Run the strategy over ``df`` and return Polars state/trade logs."""
    sigma = rolling_realised_vol(
        df["close"], config.vol_window_mins, config.minutes_per_year
    )
    engine = Engine(config)
    result = engine.run(df, sigma)

    # infer_schema_length=None: scan all rows so leading None sigma/reservation values
    # (vol warm-up / sub-floor) don't get locked to a Null dtype before floats appear.
    state_log = pl.DataFrame(
        result.state_rows,
        schema_overrides={"sigma": pl.Float64, "reservation": pl.Float64},
        infer_schema_length=None,
    )
    trade_schema = {
        "ts": pl.Datetime("ms"),
        "side": pl.Utf8,
        "level_index": pl.Int64,
        "price": pl.Float64,
        "qty": pl.Float64,
        "fee": pl.Float64,
        "holding_mins": pl.Float64,
        "round_trip_pnl": pl.Float64,
    }
    trade_log = (
        pl.DataFrame(
            result.trade_rows,
            schema_overrides={"holding_mins": pl.Float64, "round_trip_pnl": pl.Float64},
            infer_schema_length=None,
        )
        if result.trade_rows
        else pl.DataFrame(schema=trade_schema)
    )
    return BacktestResult(
        state_log=state_log,
        trade_log=trade_log,
        fill_rate=result.fill_rate,
        n_placed=result.n_placed,
        n_filled=result.n_filled,
    )
