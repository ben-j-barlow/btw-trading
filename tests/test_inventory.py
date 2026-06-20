from datetime import datetime, timedelta

import pytest

from core.inventory import InventoryState


def _ts(mins=0):
    return datetime(2024, 1, 1) + timedelta(minutes=mins)


def test_fifo_round_trip_pnl_net_of_fees():
    inv = InventoryState(cash=10_000.0)
    inv.buy(qty=0.1, price=50_000.0, ts=_ts(0), fee_rate=0.001)   # cost 5000 + 5 fee
    inv.sell(qty=0.1, price=55_000.0, ts=_ts(60), fee_rate=0.001)  # proceeds 5500 - 5.5 fee
    # gross 500; fees 5 (buy) + 5.5 (sell) = 10.5 -> net 489.5
    assert inv.realised_pnl == pytest.approx(489.5)
    assert inv.n_round_trips == 1
    assert inv.round_trips[0].holding_secs == 3600.0
    assert inv.btc == pytest.approx(0.0)


def test_fifo_matches_oldest_first():
    inv = InventoryState(cash=100_000.0)
    inv.buy(0.1, 40_000.0, _ts(0), 0.0)
    inv.buy(0.1, 50_000.0, _ts(1), 0.0)
    inv.sell(0.1, 60_000.0, _ts(2), 0.0)  # should match the 40k lot
    assert inv.round_trips[0].buy_price == 40_000.0
    assert inv.realised_pnl == pytest.approx(2_000.0)


def test_long_only_cannot_oversell():
    inv = InventoryState(cash=10_000.0)
    inv.buy(0.05, 50_000.0, _ts(0), 0.0)
    with pytest.raises(ValueError):
        inv.sell(0.1, 55_000.0, _ts(1), 0.0)


def test_equity_and_mark_to_market():
    inv = InventoryState(cash=5_000.0)
    inv.buy(0.1, 50_000.0, _ts(0), 0.0)  # cash now 0, hold 0.1 BTC
    assert inv.equity(60_000.0) == pytest.approx(6_000.0)
    assert inv.mark_to_market(60_000.0) == pytest.approx(1_000.0)
