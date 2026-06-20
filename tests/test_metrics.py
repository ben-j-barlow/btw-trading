import polars as pl

from backtest.metrics import _max_drawdown_pct, annualised_sharpe


def test_max_drawdown_hand_checked():
    equity = pl.Series("equity", [100.0, 120.0, 90.0, 110.0])
    # peak 120 -> trough 90 -> drawdown 25%
    assert _max_drawdown_pct(equity) == 25.0


def test_no_drawdown_when_monotonic():
    equity = pl.Series("equity", [100.0, 101.0, 102.0])
    assert _max_drawdown_pct(equity) == 0.0


def test_sharpe_zero_for_constant_returns():
    returns = pl.Series("r", [0.01, 0.01, 0.01, 0.01])
    assert annualised_sharpe(returns) == 0.0


def test_sharpe_positive_for_positive_drift():
    returns = pl.Series("r", [0.01, 0.02, 0.015, 0.005, 0.02])
    assert annualised_sharpe(returns, periods_per_year=24.0) > 0
