"""Walk-forward out-of-sample evaluation -- the strongest overfitting guard.

We slice the history into consecutive (in-sample, out-of-sample) folds. In each fold we
optimise the parameters on the in-sample window, then evaluate those frozen parameters on
the *next, unseen* out-of-sample window. Aggregated OOS metrics are what we actually
trust: in-sample fit is free, OOS performance is not.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import polars as pl

from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig

OPT_GRID: dict[str, list] = {
    "gamma": [0.05, 0.1, 0.2],
    "delta": [0.01, 0.015, 0.02],
}


@dataclass
class WalkForwardResult:
    folds: pl.DataFrame            # per-fold chosen params + IS/OOS metrics
    oos_summary: dict             # aggregate OOS performance


def _optimise(
    df_is: pl.DataFrame, base: GridConfig, grid: dict[str, list], metric: str
) -> tuple[GridConfig, float]:
    best_cfg, best_val = base, float("-inf")
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        cfg = replace(base, **dict(zip(keys, combo)))
        res = run_backtest(df_is, cfg)
        val = compute_metrics(res.state_log, res.trade_log, df_is, cfg)[metric]
        if val > best_val:
            best_cfg, best_val = cfg, val
    return best_cfg, best_val


def run_walkforward(
    df: pl.DataFrame,
    base_config: GridConfig,
    n_folds: int = 4,
    is_frac: float = 0.6,
    grid: dict[str, list] | None = None,
    metric: str = "total_return_pct",
) -> WalkForwardResult:
    """Rolling IS-optimise / OOS-evaluate over ``n_folds`` folds."""
    grid = grid or OPT_GRID
    n = df.height
    fold_size = n // (n_folds + 1)
    is_len = int(fold_size / (1 - is_frac) * is_frac)
    records = []

    for k in range(n_folds):
        start = k * fold_size
        is_end = start + is_len
        oos_end = is_end + fold_size
        if oos_end > n:
            break
        df_is = df.slice(start, is_end - start)
        df_oos = df.slice(is_end, oos_end - is_end)
        if df_is.height < base_config.vol_window_mins + 2 or df_oos.height < 2:
            continue

        best_cfg, is_val = _optimise(df_is, base_config, grid, metric)
        oos_res = run_backtest(df_oos, best_cfg)
        oos_m = compute_metrics(oos_res.state_log, oos_res.trade_log, df_oos, best_cfg)
        records.append(
            {
                "fold": k,
                "gamma": best_cfg.gamma,
                "delta": best_cfg.delta,
                "is_metric": is_val,
                "oos_total_return_pct": oos_m["total_return_pct"],
                "oos_sharpe": oos_m["annualised_sharpe"],
                "oos_max_drawdown_pct": oos_m["max_drawdown_pct"],
            }
        )

    folds = pl.DataFrame(records)
    if folds.is_empty():
        return WalkForwardResult(folds=folds, oos_summary={})
    mean_oos_return = float(folds["oos_total_return_pct"].mean())
    mean_is_metric = float(folds["is_metric"].mean())
    # OOS/IS decay: how much of the in-sample edge survives out-of-sample. Only meaningful
    # when the in-sample edge is positive; otherwise the ratio is uninformative -> None.
    decay = mean_oos_return / mean_is_metric if mean_is_metric > 0 else None
    oos_summary = {
        "mean_oos_return_pct": mean_oos_return,
        "mean_oos_sharpe": float(folds["oos_sharpe"].mean()),
        "worst_oos_return_pct": float(folds["oos_total_return_pct"].min()),
        "frac_oos_profitable": float((folds["oos_total_return_pct"] > 0).mean()),
        "mean_is_metric": mean_is_metric,
        "oos_is_decay_ratio": decay,
    }
    return WalkForwardResult(folds=folds, oos_summary=oos_summary)
