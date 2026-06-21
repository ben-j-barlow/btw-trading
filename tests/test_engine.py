from datetime import datetime, timedelta

import numpy as np
import polars as pl

from backtest.backtest import run_backtest
from config import GridConfig


def _v_shape(n=400, top=60_000.0, bottom=50_000.0):
    """A deterministic V: decline then recovery, with small intrabar range."""
    half = n // 2
    down = np.linspace(top, bottom, half)
    up = np.linspace(bottom, top, n - half)
    close = np.concatenate([down, up])
    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    ts = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": np.ones(n),
        }
    )


def test_buys_then_sells_on_v_shape():
    cfg = GridConfig(vol_floor=0.0, vol_window_mins=5, n_levels=5, delta=0.01,
                     rebalance_threshold=0.01)
    df = _v_shape()
    res = run_backtest(df, cfg)
    sides = res.trade_log["side"].to_list()
    assert "buy" in sides
    assert "sell" in sides
    # First trade must be a buy (start flat, long-only).
    assert sides[0] == "buy"


def test_no_lookahead(config):
    """Decisions at bar t must not depend on bars after t.

    Running on a truncated series must reproduce the early state log exactly.
    """
    cfg = GridConfig(vol_floor=0.0, vol_window_mins=5)
    df = _v_shape(n=300)
    k = 150
    full = run_backtest(df, cfg).state_log
    truncated = run_backtest(df.head(k), cfg).state_log
    cols = ["mid", "cash", "btc", "reservation", "realised_pnl"]
    assert full.head(k).select(cols).equals(truncated.select(cols))


def test_starts_flat():
    cfg = GridConfig()
    df = _v_shape()
    res = run_backtest(df, cfg)
    assert res.state_log["btc"][0] == 0.0
    assert res.state_log["cash"][0] == cfg.total_cash


def _flat_series(n=200, price=60_000.0):
    """Constant price -> realised vol collapses below any sane floor."""
    ts = [datetime(2024, 1, 1) + timedelta(minutes=i) for i in range(n)]
    col = np.full(n, price)
    return pl.DataFrame(
        {"timestamp": ts, "open": col, "high": col, "low": col, "close": col,
         "volume": np.ones(n)}
    )


def test_no_orders_while_below_vol_floor():
    """Vol filter: a dead (zero-vol) market must suspend quoting and place no orders."""
    cfg = GridConfig(vol_window_mins=5, vol_floor=0.05)
    res = run_backtest(_flat_series(), cfg)
    assert res.trade_log.height == 0
    assert res.n_filled == 0
    assert not any(res.state_log["quoting"].to_list())


def test_accounting_identity_holds_every_bar():
    """equity == cash + btc*mid on every logged bar (no value created from nothing)."""
    cfg = GridConfig(vol_floor=0.0, vol_window_mins=5, n_levels=5, delta=0.01,
                     rebalance_threshold=0.01)
    sl = run_backtest(_v_shape(), cfg).state_log
    resid = (sl["equity"] - (sl["cash"] + sl["btc"] * sl["mid"])).abs()
    assert float(resid.max()) < 1e-6
