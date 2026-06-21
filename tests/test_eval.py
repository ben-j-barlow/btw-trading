import math

from eval import montecarlo, significance, stats, stress, sweep, walkforward
from backtest.backtest import run_backtest
from config import GridConfig


def test_sweep_returns_one_row_per_combo(small_df):
    cfg = GridConfig()
    grid = {"gamma": [0.05, 0.1], "delta": [0.01, 0.02]}
    out = sweep.run_sweep(small_df, cfg, grid=grid)
    assert out.height == 4
    assert {"gamma", "delta", "total_return_pct"}.issubset(out.columns)


def test_montecarlo_ci_ordering(small_df):
    cfg = GridConfig()
    mc = montecarlo.run_montecarlo(small_df, cfg, n_paths=8, block=30)
    for col, stat in mc.summary.items():
        assert stat["ci_lower_5pct"] <= stat["ci_upper_95pct"]
        assert 0.0 <= stat["prob_positive"] <= 1.0


def test_deflated_sharpe_penalises_trials():
    observed = 0.3  # per-observation Sharpe
    n_obs = 200
    raw = stats.probabilistic_sharpe_ratio(observed, n_obs)
    deflated = stats.deflated_sharpe_ratio(
        observed, n_obs, n_trials=100, sr_variance_across_trials=0.04
    )
    assert deflated <= raw


def test_sweep_summarise(small_df):
    cfg = GridConfig()
    grid = {"gamma": [0.05, 0.1, 0.2], "delta": [0.01, 0.015, 0.02]}
    sweep_df = sweep.run_sweep(small_df, cfg, grid=grid, metric="annualised_sharpe")
    summary = sweep.summarise(sweep_df, metric="annualised_sharpe", config=cfg,
                              keys=list(grid))
    assert summary["n_trials"] == 9
    assert 0.0 <= summary["pct_positive"] <= 1.0
    assert summary["plateau_ratio"] >= 0.0
    assert summary["sr_variance"] >= 0.0
    assert {"n_trials", "pct_positive", "plateau_ratio", "default_rank_pct",
            "sr_variance"} == set(summary)


def test_walkforward_decay_present(small_df):
    cfg = GridConfig()
    wf = walkforward.run_walkforward(small_df, cfg, n_folds=3)
    assert "oos_is_decay_ratio" in wf.oos_summary
    assert "mean_is_metric" in wf.oos_summary
    d = wf.oos_summary["oos_is_decay_ratio"]
    assert d is None or math.isfinite(d)


def test_breakeven_fee_monotonic(small_df):
    cfg = GridConfig()
    table = stress.cost_sensitivity(small_df, cfg)
    assert "excess_return_pct" in table.columns
    # Higher fees never improve the net return.
    rets = table.sort("fee_rate")["total_return_pct"].to_list()
    assert all(a >= b - 1e-9 for a, b in zip(rets, rets[1:]))
    be = stress.breakeven_fee(small_df, cfg)
    assert be >= 0.0  # a fee or +inf


def test_significance_deflated_le_psr(small_df):
    cfg = GridConfig()
    sweep_df = sweep.run_sweep(small_df, cfg, metric="annualised_sharpe")
    summary = sweep.summarise(sweep_df, metric="annualised_sharpe", config=cfg)
    res = run_backtest(small_df, cfg)
    sig = significance.compute_run_significance(res.state_log, summary, cfg)
    assert 0.0 <= sig["deflated_sharpe_ratio"] <= 1.0
    assert sig["deflated_sharpe_ratio"] <= sig["psr_vs_zero"] + 1e-9
    assert sig["n_trials"] == summary["n_trials"]


def test_sortino_and_calmar_signs():
    import polars as pl

    returns = pl.Series("r", [0.02, -0.01, 0.03, -0.005, 0.01])
    assert stats.sortino_ratio(returns, periods_per_year=24.0) > 0
    assert stats.calmar_ratio(10.0, 5.0) == 2.0
    assert stats.calmar_ratio(10.0, 0.0) == 0.0
