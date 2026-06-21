"""G2 -- data-snooping-aware significance for a single run.

Wires the headline run's return series together with the parameter sweep's trial statistics
into the **Deflated Sharpe Ratio** (Bailey & Lopez de Prado). A raw/probabilistic Sharpe
flatters us because we tried many configurations; the DSR discounts the observed Sharpe by
how many trials produced it (``n_trials``) and their dispersion (``sr_variance``), returning
the probability the true Sharpe beats that data-snooping benchmark. This is the statistical
gate for the strategy -- grid strategies trivially manufacture a high Sharpe by search.
"""

from __future__ import annotations

import math

import polars as pl

from backtest.metrics import _hourly_returns
from config import GridConfig
from eval import stats


def compute_run_significance(
    state_log: pl.DataFrame,
    sweep_summary: dict,
    config: GridConfig,
) -> dict:
    """Deflated + probabilistic Sharpe for ``state_log`` given the sweep's trial stats.

    ``sweep_summary`` is the dict from :func:`eval.sweep.summarise` (needs ``n_trials`` and
    ``sr_variance``). Returns the significance metrics consumed by the readiness scorecard.
    """
    hourly = _hourly_returns(state_log)
    n_obs = hourly.len()
    std = float(hourly.std(ddof=1)) if n_obs > 1 else 0.0
    per_obs_sr = float(hourly.mean()) / std if std > 0 else 0.0

    # Higher moments of the return distribution (PSR/DSR want Pearson kurtosis: normal == 3).
    skew = float(hourly.skew()) if n_obs > 2 else 0.0
    kurt = hourly.kurtosis(fisher=False) if n_obs > 3 else 3.0
    kurt = float(kurt) if kurt is not None and not math.isnan(kurt) else 3.0
    if math.isnan(skew):
        skew = 0.0

    n_trials = int(sweep_summary.get("n_trials", 1) or 1)
    sr_variance = float(sweep_summary.get("sr_variance", 0.0) or 0.0)

    psr = stats.probabilistic_sharpe_ratio(per_obs_sr, n_obs, skew, kurt)
    dsr = stats.deflated_sharpe_ratio(per_obs_sr, n_obs, n_trials, sr_variance, skew, kurt)

    return {
        "per_obs_sharpe": per_obs_sr,
        "n_obs": int(n_obs),
        "skew": skew,
        "kurtosis": kurt,
        "n_trials": n_trials,
        "sr_variance": sr_variance,
        "psr_vs_zero": psr,
        "deflated_sharpe_ratio": dsr,
    }
