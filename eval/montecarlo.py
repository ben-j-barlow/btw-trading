"""Monte Carlo block-bootstrap of the price path -> outcome distributions.

A single backtest is one sample from a noisy process. By resampling contiguous *blocks*
of log returns (preserving short-range autocorrelation) we synthesise many alternative
price paths with the same statistical character, run the strategy on each, and report the
distribution -- and confidence intervals -- of return, Sharpe, and drawdown. Trust the
distribution, not the single point estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig


@dataclass
class MonteCarloResult:
    samples: pl.DataFrame          # one row per bootstrap path
    summary: dict                  # mean + CI for each metric


def _block_bootstrap_closes(closes: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Resample log returns in contiguous blocks, rebuild a price path from close[0]."""
    log_ret = np.diff(np.log(closes))
    n = len(log_ret)
    out = np.empty(n)
    filled = 0
    while filled < n:
        start = rng.integers(0, n - block + 1)
        take = min(block, n - filled)
        out[filled:filled + take] = log_ret[start:start + take]
        filled += take
    return closes[0] * np.exp(np.concatenate([[0.0], np.cumsum(out)]))


def _path_to_ohlcv(closes: np.ndarray, template: pl.DataFrame) -> pl.DataFrame:
    """Wrap a synthetic close path into a minimal OHLCV frame reusing template timestamps.

    High/low are taken as a small envelope around adjacent closes so the cross-fill logic
    still has intrabar range to work with.
    """
    open_ = np.empty_like(closes)
    open_[0] = closes[0]
    open_[1:] = closes[:-1]
    hi = np.maximum(open_, closes) * 1.0005
    lo = np.minimum(open_, closes) * 0.9995
    return pl.DataFrame(
        {
            "timestamp": template["timestamp"][: len(closes)],
            "open": open_,
            "high": hi,
            "low": lo,
            "close": closes,
            "volume": np.ones(len(closes)),
        }
    )


def _percentile(s: pl.Series, q: float) -> float:
    return float(s.quantile(q, interpolation="linear"))


def run_montecarlo(
    df: pl.DataFrame,
    config: GridConfig,
    n_paths: int = 200,
    block: int = 60,
) -> MonteCarloResult:
    """Bootstrap ``n_paths`` price paths and summarise the metric distribution."""
    rng = np.random.default_rng(config.seed)
    closes = df["close"].to_numpy()
    records = []
    for _ in range(n_paths):
        path = _block_bootstrap_closes(closes, block, rng)
        synth = _path_to_ohlcv(path, df)
        result = run_backtest(synth, config)
        m = compute_metrics(result.state_log, result.trade_log, synth, config)
        records.append(
            {
                "total_return_pct": m["total_return_pct"],
                "annualised_sharpe": m["annualised_sharpe"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "excess_return_pct": m["excess_return_pct"],
            }
        )
    samples = pl.DataFrame(records)
    summary = {}
    for col in samples.columns:
        s = samples[col]
        summary[col] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "ci_lower_5pct": _percentile(s, 0.05),
            "ci_upper_95pct": _percentile(s, 0.95),
            "prob_positive": float((s > 0).mean()),
        }
    return MonteCarloResult(samples=samples, summary=summary)
