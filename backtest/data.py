"""OHLCV data: CCXT Binance fetch (cached), synthetic fallback, and a Polars loader.

Every path returns the same typed Polars frame::

    timestamp: Datetime[ms]  | open, high, low, close, volume: Float64

so the engine never knows or cares where the data came from.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

OHLCV_SCHEMA = {
    "timestamp": pl.Datetime("ms"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _cache_path(symbol: str, timeframe: str) -> Path:
    safe = symbol.replace("/", "")
    return DATA_DIR / f"{safe}_{timeframe}.csv"


def load_csv(path: str | Path) -> pl.DataFrame:
    """Load a Binance-schema OHLCV CSV into the canonical typed frame.

    Accepts either an epoch-ms ``timestamp`` column or an ISO datetime string.
    """
    df = pl.read_csv(path)
    if df["timestamp"].dtype in (pl.Int64, pl.Int32, pl.UInt64):
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    else:
        df = df.with_columns(
            pl.col("timestamp").str.to_datetime(time_unit="ms", strict=False)
        )
    return df.select(
        pl.col("timestamp").cast(pl.Datetime("ms")),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
    ).sort("timestamp")


def fetch_ccxt_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1m",
    limit: int = 1000,
    since: int | None = None,
    use_cache: bool = True,
) -> pl.DataFrame:
    """Fetch paginated OHLCV from Binance via ccxt and cache to CSV.

    LIVE HOOK: in production the strategy consumes a streaming feed / websocket; this
    REST pull is a backtest convenience only.
    """
    cache = _cache_path(symbol, timeframe)
    if use_cache and cache.exists():
        return load_csv(cache)

    import ccxt  # local import: ccxt is optional for the synthetic path

    exchange = ccxt.binance({"enableRateLimit": True})
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    if since is None:
        since = exchange.milliseconds() - limit * tf_ms

    rows: list[list[float]] = []
    cursor = since
    while len(rows) < limit:
        batch = exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + tf_ms
        if len(batch) < 1000:
            break
    rows = rows[:limit]

    df = pl.DataFrame(
        rows, schema=["timestamp", "open", "high", "low", "close", "volume"], orient="row"
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    df = df.select(
        "timestamp",
        *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "volume")],
    ).sort("timestamp")

    if use_cache:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.write_csv(cache)
    return df


def generate_synthetic_ohlcv(
    n_mins: int = 60 * 24 * 7,
    p0: float = 60_000.0,
    mu: float = 0.0,
    annual_vol: float = 0.6,
    jump_prob: float = 0.001,
    jump_scale: float = 0.03,
    seed: int = 42,
    start: datetime | None = None,
) -> pl.DataFrame:
    """Generate GBM-with-jumps 1-minute OHLCV. Deterministic given ``seed``.

    Used as an offline fallback so the backtest always runs without network access.
    """
    rng = np.random.default_rng(seed)
    minutes_per_year = 365.0 * 24.0 * 60.0
    dt = 1.0 / minutes_per_year
    sigma = annual_vol

    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt) * rng.standard_normal(n_mins)
    jumps = rng.random(n_mins) < jump_prob
    jump_sizes = rng.normal(0.0, jump_scale, n_mins) * jumps
    log_steps = drift + diffusion + jump_sizes

    log_price = np.log(p0) + np.cumsum(log_steps)
    close = np.exp(log_price)
    open_ = np.empty_like(close)
    open_[0] = p0
    open_[1:] = close[:-1]

    # Build plausible intrabar high/low around open/close.
    wick = np.abs(rng.normal(0.0, sigma * math.sqrt(dt), n_mins)) * close
    hi = np.maximum(open_, close) + wick
    lo = np.minimum(open_, close) - wick
    volume = rng.gamma(2.0, 1.0, n_mins)

    if start is None:
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ts = pl.datetime_range(
        start, start + _minutes(n_mins - 1), interval="1m", eager=True, time_unit="ms"
    ).dt.replace_time_zone(None)

    return pl.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": hi,
            "low": lo,
            "close": close,
            "volume": volume,
        }
    )


def _minutes(n: int):
    from datetime import timedelta

    return timedelta(minutes=n)


def get_data(
    symbol: str = "BTC/USDT",
    timeframe: str = "1m",
    limit: int = 60 * 24 * 7,
    prefer: str = "synthetic",
    seed: int = 42,
) -> tuple[pl.DataFrame, str]:
    """Return (ohlcv, source_label). ``prefer='ccxt'`` tries live/cache then falls back."""
    if prefer == "ccxt":
        try:
            return fetch_ccxt_ohlcv(symbol, timeframe, limit=limit), f"ccxt:{symbol}"
        except Exception as exc:  # noqa: BLE001 -- any network/ccxt failure -> fallback
            print(f"[data] ccxt fetch failed ({exc!r}); using synthetic data")
    return generate_synthetic_ohlcv(n_mins=limit, seed=seed), "synthetic"
