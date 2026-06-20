"""Risk-adjusted statistics and data-snooping-aware significance tests.

The headline trust metric is the **Deflated Sharpe Ratio** (Bailey & Lopez de Prado):
a raw Sharpe looks impressive partly because we tried many parameter combinations. The
deflated/probabilistic Sharpe discounts the observed Sharpe by how many trials produced
it and by the return distribution's skew/kurtosis, giving the probability the true Sharpe
exceeds zero.
"""

from __future__ import annotations

import math

import polars as pl
from scipy_stub import norm_cdf  # tiny local normal CDF (no scipy dependency)

_HOURS_PER_YEAR = 365.0 * 24.0


def sortino_ratio(returns: pl.Series, periods_per_year: float = _HOURS_PER_YEAR) -> float:
    """Annualised Sortino: excess return over downside deviation only."""
    if returns.len() < 2:
        return 0.0
    mean = float(returns.mean())
    downside = returns.filter(returns < 0)
    if downside.len() == 0:
        return 0.0
    dd = float((downside**2).mean()) ** 0.5
    if dd == 0:
        return 0.0
    return (mean / dd) * math.sqrt(periods_per_year)


def calmar_ratio(total_return_pct: float, max_drawdown_pct: float) -> float:
    """Return over max drawdown. Higher is better; undefined drawdown -> 0."""
    if max_drawdown_pct <= 0:
        return 0.0
    return total_return_pct / max_drawdown_pct


def probabilistic_sharpe_ratio(
    observed_sr: float,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark_sr: float = 0.0,
) -> float:
    """P(true Sharpe > benchmark) given the observed (non-annualised) Sharpe.

    ``observed_sr`` and ``benchmark_sr`` are per-observation Sharpe ratios.
    """
    if n_obs < 2:
        return 0.0
    denom = math.sqrt(
        1.0 - skew * observed_sr + ((kurtosis - 1.0) / 4.0) * observed_sr**2
    )
    if denom == 0:
        return 0.0
    z = (observed_sr - benchmark_sr) * math.sqrt(n_obs - 1) / denom
    return norm_cdf(z)


def deflated_sharpe_ratio(
    observed_sr: float,
    n_obs: int,
    n_trials: int,
    sr_variance_across_trials: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Deflated Sharpe: PSR against a benchmark inflated by multiple-testing.

    With ``n_trials`` independent strategy configurations tried, the expected maximum
    Sharpe under the null (true SR = 0) is positive; we test the observed SR against that
    bar. Returns P(true SR > that data-snooping benchmark).
    """
    if n_trials < 1:
        n_trials = 1
    if sr_variance_across_trials <= 0:
        sr_variance_across_trials = max(observed_sr**2, 1e-6)

    euler_mascheroni = 0.5772156649
    # Expected max of n_trials standard normals (Bailey & Lopez de Prado approximation).
    e_max = (1 - euler_mascheroni) * _inv_norm(1 - 1.0 / n_trials) + euler_mascheroni * (
        _inv_norm(1 - 1.0 / (n_trials * math.e))
    )
    benchmark_sr = math.sqrt(sr_variance_across_trials) * e_max
    return probabilistic_sharpe_ratio(
        observed_sr, n_obs, skew, kurtosis, benchmark_sr=benchmark_sr
    )


def _inv_norm(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation)."""
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
