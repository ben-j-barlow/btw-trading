"""Parameter sensitivity sweeps -> robustness surfaces.

Sweeping a grid of (gamma, delta, n_levels, kappa) and recording a headline metric for
each tells you whether profitability sits on a broad plateau (trustworthy) or a single
fragile peak (likely overfit). The result frame feeds a Plotly heatmap in the report.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import polars as pl

from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig

# Default 2-D grid; the report renders the first two swept params as a heatmap.
DEFAULT_GRID: dict[str, list] = {
    "gamma": [0.01, 0.05, 0.1, 0.2, 0.5],
    "delta": [0.005, 0.01, 0.015, 0.02, 0.03],
}


def run_sweep(
    df: pl.DataFrame,
    base_config: GridConfig,
    grid: dict[str, list] | None = None,
    metric: str = "total_return_pct",
) -> pl.DataFrame:
    """Run a backtest for each parameter combination; return one row per combo."""
    grid = grid or DEFAULT_GRID
    keys = list(grid)
    records = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        overrides = dict(zip(keys, combo))
        cfg = replace(base_config, **overrides)
        result = run_backtest(df, cfg)
        metrics = compute_metrics(result.state_log, result.trade_log, df, cfg)
        metrics["fill_rate"] = result.fill_rate
        rec = {**overrides, **{k: metrics[k] for k in metrics}}
        records.append(rec)
    out = pl.DataFrame(records)
    # Surface the chosen metric first for convenience.
    if metric in out.columns:
        out = out.select([*keys, metric, *[c for c in out.columns if c not in (*keys, metric)]])
    return out
