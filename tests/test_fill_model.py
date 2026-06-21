"""Realistic (pessimistic) fill model: fewer fills, maker fees, still deterministic."""

from __future__ import annotations

from dataclasses import replace

from backtest.backtest import run_backtest
from config import GridConfig


def test_pessimistic_fills_no_more_than_touch(small_df):
    touch = GridConfig(vol_window_mins=5)
    pess = replace(touch, fill_model="pessimistic", fill_through_bps=50.0)
    n_touch = run_backtest(small_df, touch).n_filled
    n_pess = run_backtest(small_df, pess).n_filled
    # Requiring trade-through can only remove fills, never add them.
    assert n_pess <= n_touch


def test_pessimistic_charges_maker_fee(small_df):
    """With maker_fee_rate=0 and no trade-through gap, pessimistic fills pay zero fees,
    while the touch model on the same path pays its taker fee."""
    pess = GridConfig(vol_window_mins=5, fill_model="pessimistic",
                      maker_fee_rate=0.0, fill_through_bps=0.0)
    touch = GridConfig(vol_window_mins=5, fee_rate=0.001)
    pess_res = run_backtest(small_df, pess)
    touch_res = run_backtest(small_df, touch)
    assert pess_res.n_filled > 0
    assert float(pess_res.state_log["fees_paid"][-1]) == 0.0
    assert float(touch_res.state_log["fees_paid"][-1]) > 0.0


def test_pessimistic_is_deterministic(small_df):
    cfg = GridConfig(vol_window_mins=5, fill_model="pessimistic")
    a = run_backtest(small_df, cfg).state_log
    b = run_backtest(small_df, cfg).state_log
    assert a["equity"].to_list() == b["equity"].to_list()


def test_touch_default_unchanged(small_df):
    """Default config must still use the touch model (back-compat)."""
    assert GridConfig().fill_model == "touch"
