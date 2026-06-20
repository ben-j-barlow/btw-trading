from eval import montecarlo, stats, sweep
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


def test_sortino_and_calmar_signs():
    import polars as pl

    returns = pl.Series("r", [0.02, -0.01, 0.03, -0.005, 0.01])
    assert stats.sortino_ratio(returns, periods_per_year=24.0) > 0
    assert stats.calmar_ratio(10.0, 5.0) == 2.0
    assert stats.calmar_ratio(10.0, 0.0) == 0.0
