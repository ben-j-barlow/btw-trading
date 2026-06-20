"""Persist and query backtest runs.

Layout::

    runs/
      registry.db                  # SQLite index: one row per run (config + metrics)
      <run_id>/
        config.json
        metrics.json
        meta.json                  # fingerprint: data/config hashes, seed, versions
        state_log.parquet
        trade_log.parquet
        report.html                # written by report.report

The SQLite index lets you rank/compare runs without touching the Parquet logs; the
Parquet files hold the heavy time series for deep-dive analysis.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from config import GridConfig
from storage.fingerprint import RunFingerprint, config_hash, make_fingerprint

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def _registry_path() -> Path:
    return RUNS_DIR / "registry.db"


def _connect() -> sqlite3.Connection:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_registry_path())
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id        TEXT PRIMARY KEY,
            created_at    TEXT NOT NULL,
            kind          TEXT NOT NULL,
            config_hash   TEXT NOT NULL,
            data_hash     TEXT NOT NULL,
            data_source   TEXT,
            config_json   TEXT NOT NULL,
            metrics_json  TEXT NOT NULL
        )
        """
    )
    return conn


def make_run_id(config: GridConfig, kind: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}_{kind}_{config_hash(config)[:8]}"


def save_run(
    config: GridConfig,
    df: pl.DataFrame,
    state_log: pl.DataFrame,
    trade_log: pl.DataFrame,
    metrics: dict,
    data_source: str,
    kind: str = "run",
    fingerprint: RunFingerprint | None = None,
) -> str:
    """Persist a run (folder + parquet logs + registry row). Returns the run_id."""
    run_id = make_run_id(config, kind)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    fp = fingerprint or make_fingerprint(config, df, data_source)

    (run_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (run_dir / "meta.json").write_text(json.dumps(fp.to_dict(), indent=2))
    state_log.write_parquet(run_dir / "state_log.parquet")
    trade_log.write_parquet(run_dir / "trade_log.parquet")

    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                datetime.now(timezone.utc).isoformat(),
                kind,
                fp.config_hash,
                fp.data_hash,
                data_source,
                json.dumps(config.to_dict()),
                json.dumps(metrics, default=str),
            ),
        )
    return run_id


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def load_run(run_id: str) -> dict:
    """Load a persisted run's config, metrics, meta, and Parquet logs."""
    d = run_dir(run_id)
    if not d.exists():
        raise FileNotFoundError(f"no such run: {run_id}")
    return {
        "run_id": run_id,
        "config": GridConfig.from_dict(json.loads((d / "config.json").read_text())),
        "metrics": json.loads((d / "metrics.json").read_text()),
        "meta": json.loads((d / "meta.json").read_text()),
        "state_log": pl.read_parquet(d / "state_log.parquet"),
        "trade_log": pl.read_parquet(d / "trade_log.parquet"),
    }


def list_runs(kind: str | None = None) -> pl.DataFrame:
    """Return a Polars frame of all registry rows (optionally filtered by kind)."""
    with _connect() as conn:
        if kind:
            rows = conn.execute(
                "SELECT * FROM runs WHERE kind = ? ORDER BY created_at DESC", (kind,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame([dict(r) for r in rows])


def compare_runs(metric_keys: list[str] | None = None) -> pl.DataFrame:
    """Flatten registry metrics into a leaderboard frame for cross-run comparison."""
    runs = list_runs()
    if runs.is_empty():
        return runs
    records = []
    for row in runs.iter_rows(named=True):
        metrics = json.loads(row["metrics_json"])
        rec = {"run_id": row["run_id"], "kind": row["kind"], "created_at": row["created_at"]}
        if metric_keys:
            rec.update({k: metrics.get(k) for k in metric_keys})
        else:
            rec.update(metrics)
        records.append(rec)
    return pl.DataFrame(records)
