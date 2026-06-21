"""Parameter sensitivity sweeps -> robustness surfaces.

Sweeping a grid of (gamma, delta, n_levels, kappa) and recording a headline metric for
each tells you whether profitability sits on a broad plateau (trustworthy) or a single
fragile peak (likely overfit). The result frame feeds a Plotly heatmap in the report.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np
import polars as pl

from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig

_HOURS_PER_YEAR = 365.0 * 24.0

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


def summarise(
    sweep_df: pl.DataFrame,
    metric: str = "total_return_pct",
    config: GridConfig | None = None,
    keys: list[str] | None = None,
) -> dict:
    """Reduce a sweep frame to the robustness numbers the readiness scorecard needs.

    * ``pct_positive``     -- fraction of grid cells with ``metric`` > 0 (broad edge vs spike).
    * ``plateau_ratio``    -- best cell's 4-neighbour mean / best cell (1.0 == flat plateau,
                              near 0 == a lone fragile peak). Uses the first two swept keys.
    * ``default_rank_pct`` -- percentile rank of ``config``'s cell within the grid (0 worst,
                              1 best); None if the default params aren't on the grid.
    * ``n_trials``         -- number of configurations tried (feeds the Deflated Sharpe).
    * ``sr_variance``      -- variance of the per-observation Sharpe across trials (feeds DSR).
    """
    keys = keys or list(DEFAULT_GRID)
    n_trials = sweep_df.height
    vals = sweep_df[metric].to_numpy()
    pct_positive = float((vals > 0).mean()) if n_trials else 0.0

    plateau_ratio = _plateau_ratio(sweep_df, metric, keys)

    default_rank_pct = None
    if config is not None and all(k in sweep_df.columns for k in keys):
        mask = pl.lit(True)
        for k in keys:
            mask = mask & (pl.col(k) == getattr(config, k))
        cell = sweep_df.filter(mask)
        if cell.height:
            target = float(cell[metric][0])
            default_rank_pct = float((vals < target).mean())

    sr_variance = 0.0
    if "annualised_sharpe" in sweep_df.columns and n_trials > 1:
        per_obs_sr = sweep_df["annualised_sharpe"].to_numpy() / math.sqrt(_HOURS_PER_YEAR)
        sr_variance = float(np.var(per_obs_sr, ddof=1))

    return {
        "n_trials": int(n_trials),
        "pct_positive": pct_positive,
        "plateau_ratio": plateau_ratio,
        "default_rank_pct": default_rank_pct,
        "sr_variance": sr_variance,
    }


def _plateau_ratio(sweep_df: pl.DataFrame, metric: str, keys: list[str]) -> float:
    """Best cell's mean 4-neighbour value / best cell value over the 2-D (keys) grid."""
    if len(keys) < 2 or not all(k in sweep_df.columns for k in keys):
        return 0.0
    pivot = sweep_df.pivot(values=metric, index=keys[1], on=keys[0], aggregate_function="mean").sort(keys[1])
    matrix = pivot.drop(keys[1]).to_numpy()
    if matrix.size == 0:
        return 0.0
    best_idx = np.unravel_index(np.nanargmax(matrix), matrix.shape)
    best = matrix[best_idx]
    if best <= 0 or math.isnan(best):
        return 0.0
    r, c = best_idx
    neigh = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < matrix.shape[0] and 0 <= cc < matrix.shape[1] and not math.isnan(matrix[rr, cc]):
            neigh.append(matrix[rr, cc])
    if not neigh:
        return 0.0
    return float(np.mean(neigh) / best)
