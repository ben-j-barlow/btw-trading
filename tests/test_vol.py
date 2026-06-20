import math

import polars as pl

from core.vol import annualise, rolling_realised_vol


def test_leading_values_null_until_warm():
    closes = pl.Series("close", [100.0, 101.0, 102.0, 101.0, 103.0, 104.0])
    sigma = rolling_realised_vol(closes, window_mins=3, minutes_per_year=525_600.0)
    # First `window` entries are null (need window log-returns).
    assert sigma[:3].null_count() == 3
    assert sigma[3] is not None


def test_constant_price_zero_vol():
    closes = pl.Series("close", [100.0] * 10)
    sigma = rolling_realised_vol(closes, window_mins=3, minutes_per_year=525_600.0)
    assert float(sigma.drop_nulls().max()) == 0.0


def test_annualise_scaling():
    assert annualise(0.01, 525_600.0) == 0.01 * math.sqrt(525_600.0)
