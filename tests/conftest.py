"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from backtest.data import generate_synthetic_ohlcv
from config import GridConfig


@pytest.fixture
def small_df():
    return generate_synthetic_ohlcv(n_mins=60 * 24, p0=60_000.0, seed=7)


@pytest.fixture
def config():
    return GridConfig()
