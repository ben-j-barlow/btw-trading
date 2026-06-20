"""Deterministic fingerprints so every run is reproducible and auditable.

A run is fully described by (config, data, seed, code). We hash each so two runs can be
compared for identity and so a stored result can be trusted to be regenerable.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

from config import GridConfig


def config_hash(config: GridConfig) -> str:
    payload = json.dumps(config.to_dict(), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def data_hash(df: pl.DataFrame) -> str:
    """Stable hash of the OHLCV content (order-sensitive)."""
    return hashlib.sha256(df.hash_rows().to_numpy().tobytes()).hexdigest()


def _versions() -> dict[str, str]:
    import ccxt  # local import keeps the synthetic path ccxt-free

    return {
        "python": platform.python_version(),
        "polars": pl.__version__,
        "numpy": np.__version__,
        "ccxt": ccxt.__version__,
    }


@dataclass(frozen=True)
class RunFingerprint:
    config_hash: str
    data_hash: str
    seed: int
    data_source: str
    n_bars: int
    date_start: str
    date_end: str
    versions: dict[str, str]

    def to_dict(self) -> dict:
        return asdict(self)


def make_fingerprint(
    config: GridConfig, df: pl.DataFrame, data_source: str
) -> RunFingerprint:
    try:
        versions = _versions()
    except Exception:  # noqa: BLE001 -- ccxt optional
        versions = {"python": platform.python_version(), "polars": pl.__version__}
    return RunFingerprint(
        config_hash=config_hash(config),
        data_hash=data_hash(df),
        seed=config.seed,
        data_source=data_source,
        n_bars=df.height,
        date_start=str(df["timestamp"][0]),
        date_end=str(df["timestamp"][-1]),
        versions=versions,
    )
