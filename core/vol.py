"""Rolling realised volatility from a Polars price series.

We work with 1-minute close prices. Per-minute log returns have a rolling standard
deviation over ``window_mins`` bars; this is then annualised by ``sqrt(minutes/yr)`` so
that ``sigma`` is directly comparable to ``GridConfig.vol_floor`` (also annualised).
"""

from __future__ import annotations

import math

import polars as pl


def rolling_realised_vol(
    closes: pl.Series,
    window_mins: int,
    minutes_per_year: float,
) -> pl.Series:
    """Annualised rolling realised volatility aligned to ``closes``.

    The first ``window_mins`` entries are null (insufficient lookback); callers should
    treat null vol as "not yet warmed up" and suspend quoting, same as a sub-floor vol.

    Parameters
    ----------
    closes:
        Close prices, one per 1-minute bar, in chronological order.
    window_mins:
        Lookback window (number of bars) for the rolling std of log returns.
    minutes_per_year:
        Annualisation factor (bars per year) -- ``sqrt`` of this scales per-bar vol.
    """
    if window_mins < 2:
        raise ValueError(f"window_mins must be >= 2, got {window_mins}")

    ann = math.sqrt(minutes_per_year)
    log_ret = (closes / closes.shift(1)).log()
    # min_samples=window_mins -> leading values stay null until the window is full.
    per_bar = log_ret.rolling_std(window_size=window_mins, min_samples=window_mins)
    return (per_bar * ann).alias("sigma")


def annualise(per_bar_vol: float, minutes_per_year: float) -> float:
    """Convert a single per-bar vol figure to annualised units."""
    return per_bar_vol * math.sqrt(minutes_per_year)
