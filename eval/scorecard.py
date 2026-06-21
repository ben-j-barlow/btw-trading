"""Trading Readiness Scorecard -- the end-to-end verdict over the validation ladder.

Reads the persisted study rows (run / sweep / walkforward / montecarlo / significance /
stress) back from the registry, scores each metric against :class:`ReadinessThresholds`
(the single source of truth for every threshold in ``TESTING_PLAN.md``), and emits a
GO / CONTINGENT / NO-GO verdict.

Two hard gates decide live capital: **G1** out-of-sample edge (walk-forward) and **G2**
statistical significance (Deflated Sharpe). Gates can only pass on **real CCXT data** -- a
stage run on synthetic data forces its gate rows to FAIL, so a GO verdict can never come
from synthetic results.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field

import polars as pl

from storage import registry

GATE_KINDS = ("walkforward", "significance")  # stages whose data must be real to gate


@dataclass(frozen=True)
class ReadinessThresholds:
    """Quantitative pass bars (mirrors TESTING_PLAN.md sections 2 & 4)."""

    # S1 baseline (run)
    min_total_return_pct: float = 0.0
    min_excess_return_pct: float = 0.0
    fill_rate_lo: float = 0.20
    fill_rate_hi: float = 0.90
    max_inventory_utilisation: float = 0.85
    max_baseline_drawdown_pct: float = 25.0
    min_round_trips: int = 100
    # S2 cost (stress)
    min_breakeven_fee: float = 0.002
    # S3 sweep
    min_pct_positive: float = 0.60
    min_plateau_ratio: float = 0.70
    # S4 walk-forward (G1)
    min_frac_oos_profitable: float = 0.75
    min_mean_oos_sharpe: float = 1.0
    min_worst_oos_return_pct: float = -10.0
    min_oos_is_decay_ratio: float = 0.50
    # S5 Monte Carlo
    min_mc_prob_positive: float = 0.95
    min_mc_return_ci_lower: float = -5.0
    max_mc_dd_95: float = 30.0
    # S6 significance (G2)
    min_deflated_sharpe: float = 0.95
    # S7 regime / crash (stress)
    max_regime_drawdown_pct: float = 35.0
    max_crash_drawdown_pct: float = 40.0
    # Verdict rule
    min_rows_to_pass: int = 18
    total_rows: int = 23


@dataclass
class ScorecardRow:
    n: int
    metric: str
    source: str            # registry kind (or "pytest")
    threshold: str
    gate: bool
    value: object = None
    passed: bool | None = None   # None == data missing
    note: str = ""


@dataclass
class Scorecard:
    rows: list[ScorecardRow]
    verdict: str
    data_hash: str | None
    data_source: str | None
    is_real_data: bool
    anchor_run_id: str | None
    n_passed: int = 0
    notes: list[str] = field(default_factory=list)


def compute_verdict(
    rows: list["ScorecardRow"], thresholds: ReadinessThresholds | None = None
) -> tuple[str, int]:
    """Apply the verdict rule: NO-GO if any gate fails; GO if all gates pass and
    >= min_rows_to_pass rows pass; else CONTINGENT. Returns (verdict, n_passed)."""
    th = thresholds or ReadinessThresholds()
    n_passed = sum(1 for r in rows if r.passed is True)
    gates_ok = all(r.passed is True for r in rows if r.gate)
    if not gates_ok:
        return "NO-GO", n_passed
    if n_passed >= th.min_rows_to_pass:
        return "GO", n_passed
    return "CONTINGENT", n_passed


# ----------------------------------------------------------------------- comparators
def _ge(v, t): return v >= t
def _gt(v, t): return v > t
def _le(v, t): return v <= t
def _between(v, t): return t[0] <= v <= t[1]


def _latest_by_kind(runs: pl.DataFrame, data_hash: str) -> dict[str, dict]:
    """Newest metrics dict per kind among rows sharing ``data_hash``. runs is created_at DESC."""
    out: dict[str, dict] = {}
    src: dict[str, str] = {}
    for row in runs.iter_rows(named=True):
        if row["data_hash"] != data_hash:
            continue
        kind = row["kind"]
        if kind not in out:
            out[kind] = json.loads(row["metrics_json"])
            src[kind] = row["data_source"] or ""
    return {"metrics": out, "sources": src}


def build_scorecard(
    target_run_id: str | None = None,
    thresholds: ReadinessThresholds | None = None,
    run_tests: bool = True,
) -> Scorecard:
    """Assemble the scorecard from registry rows sharing one data fingerprint."""
    th = thresholds or ReadinessThresholds()
    runs = registry.list_runs()
    if runs.is_empty():
        return Scorecard([], "NO-GO", None, None, False, None,
                         notes=["no runs recorded -- run the ladder first"])

    # Anchor: the chosen run-id, else the latest 'run' row, else the latest row of any kind.
    anchor = None
    if target_run_id:
        m = runs.filter(pl.col("run_id") == target_run_id)
        anchor = m.row(0, named=True) if m.height else None
    if anchor is None:
        r = runs.filter(pl.col("kind") == "run")
        anchor = r.row(0, named=True) if r.height else runs.row(0, named=True)

    data_hash = anchor["data_hash"]
    data_source = anchor["data_source"] or ""
    is_real = data_source.startswith("ccxt")
    by_kind = _latest_by_kind(runs, data_hash)
    metrics, sources = by_kind["metrics"], by_kind["sources"]

    # S0 / edge-case safety: backed by the invariant test suite (determinism, no-lookahead,
    # accounting identity, long-only, vol-floor). One pytest run decides these rows.
    tests_ok: bool | None = None
    if run_tests:
        proc = subprocess.run(["uv", "run", "pytest", "-q"], capture_output=True, text=True)
        tests_ok = proc.returncode == 0

    rows: list[ScorecardRow] = []

    def add(n, metric, kind, key, op, thr, thr_str, gate):
        """Score one metric row from the stored metrics dict for ``kind``."""
        row = ScorecardRow(n, metric, kind, thr_str, gate)
        md = metrics.get(kind)
        if md is None or key not in md or md[key] is None:
            row.passed = None
            row.note = f"no {kind} run" if md is None else f"{key} missing"
            rows.append(row)
            return
        val = md[key]
        row.value = val
        # Real-data requirement: a gating stage on synthetic data cannot pass.
        if gate and kind in GATE_KINDS and not (sources.get(kind, "").startswith("ccxt")):
            row.passed = False
            row.note = "synthetic -- not evidence"
            rows.append(row)
            return
        row.passed = op(val, thr)
        rows.append(row)

    def add_test_row(n, metric, gate):
        rows.append(ScorecardRow(
            n, metric, "pytest", "exit 0", gate,
            value=tests_ok, passed=tests_ok,
            note="" if tests_ok else ("skipped" if tests_ok is None else "suite failed"),
        ))

    # --- S0 correctness (gates) ---
    add_test_row(1, "pytest pass", True)
    add_test_row(2, "determinism", True)
    add_test_row(3, "accounting identity", True)
    # --- S1 baseline ---
    add(4, "total_return_pct", "run", "total_return_pct", _gt, th.min_total_return_pct, "> 0", False)
    add(5, "excess_return_pct", "run", "excess_return_pct", _gt, th.min_excess_return_pct, "> 0", False)
    add(6, "fill_rate", "run", "fill_rate", _between, (th.fill_rate_lo, th.fill_rate_hi),
        f"{th.fill_rate_lo}-{th.fill_rate_hi}", False)
    add(7, "inventory_utilisation", "run", "inventory_utilisation", _le, th.max_inventory_utilisation,
        f"< {th.max_inventory_utilisation}", False)
    add(8, "max_drawdown_pct", "run", "max_drawdown_pct", _le, th.max_baseline_drawdown_pct,
        f"< {th.max_baseline_drawdown_pct}%", False)
    add(9, "n_round_trips", "run", "n_round_trips", _ge, th.min_round_trips,
        f">= {th.min_round_trips}", False)
    # --- S2 cost ---
    add(10, "breakeven fee", "stress", "breakeven_fee", _ge, th.min_breakeven_fee,
        f">= {th.min_breakeven_fee}", False)
    # --- S3 sweep ---
    add(11, "sweep pct positive", "sweep", "pct_positive", _ge, th.min_pct_positive,
        f">= {th.min_pct_positive}", False)
    add(12, "sweep plateau ratio", "sweep", "plateau_ratio", _ge, th.min_plateau_ratio,
        f">= {th.min_plateau_ratio}", False)
    # --- S4 walk-forward (G1) ---
    add(13, "frac_oos_profitable", "walkforward", "frac_oos_profitable", _ge,
        th.min_frac_oos_profitable, f">= {th.min_frac_oos_profitable}", True)
    add(14, "mean_oos_sharpe", "walkforward", "mean_oos_sharpe", _ge, th.min_mean_oos_sharpe,
        f">= {th.min_mean_oos_sharpe}", True)
    add(15, "worst_oos_return_pct", "walkforward", "worst_oos_return_pct", _ge,
        th.min_worst_oos_return_pct, f">= {th.min_worst_oos_return_pct}%", True)
    add(16, "oos_is_decay_ratio", "walkforward", "oos_is_decay_ratio", _ge,
        th.min_oos_is_decay_ratio, f">= {th.min_oos_is_decay_ratio}", True)
    # --- S5 Monte Carlo ---
    add(17, "MC prob_positive", "montecarlo", "total_return_pct__prob_positive", _ge,
        th.min_mc_prob_positive, f">= {th.min_mc_prob_positive}", False)
    add(18, "MC return ci_lower_5pct", "montecarlo", "total_return_pct__ci_lower_5pct", _gt,
        th.min_mc_return_ci_lower, f"> {th.min_mc_return_ci_lower}%", False)
    add(19, "MC max_dd 95th pct", "montecarlo", "max_drawdown_pct__ci_upper_95pct", _le,
        th.max_mc_dd_95, f"< {th.max_mc_dd_95}%", False)
    # --- S6 significance (G2) ---
    add(20, "Deflated Sharpe", "significance", "deflated_sharpe_ratio", _ge,
        th.min_deflated_sharpe, f">= {th.min_deflated_sharpe}", True)
    # --- S7 regime / crash ---
    add(21, "worst regime DD", "stress", "worst_regime_max_drawdown_pct", _le,
        th.max_regime_drawdown_pct, f"< {th.max_regime_drawdown_pct}%", False)
    add(22, "crash DD", "stress", "crash_max_drawdown_pct", _le, th.max_crash_drawdown_pct,
        f"< {th.max_crash_drawdown_pct}%", False)
    # --- S8 edge-case safety (gate, backed by suite) ---
    add_test_row(23, "edge-case safety", True)

    verdict, n_passed = compute_verdict(rows, th)

    notes = []
    if not is_real:
        notes.append(f"anchor data is '{data_source}' -- gates require real CCXT data; GO impossible")
    missing = sorted({r.source for r in rows if r.passed is None and r.source != "pytest"})
    if missing:
        notes.append(f"missing stages/metrics for this data_hash: {', '.join(missing)}")

    return Scorecard(
        rows=rows, verdict=verdict, data_hash=data_hash, data_source=data_source,
        is_real_data=is_real, anchor_run_id=anchor["run_id"], n_passed=n_passed, notes=notes,
    )


def format_scorecard(sc: Scorecard) -> str:
    """Plain-text rendering of the scorecard for the CLI."""
    def mark(p):
        return "PASS" if p is True else ("FAIL" if p is False else "----")

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    lines = [
        f"Trading Readiness Scorecard  (anchor: {sc.anchor_run_id}, source: {sc.data_source})",
        "=" * 78,
        f"{'#':>2}  {'metric':<26} {'source':<13} {'threshold':<14} {'value':>10}  G  {'':<4}",
        "-" * 78,
    ]
    for r in sc.rows:
        gate = "G" if r.gate else " "
        note = f"  ({r.note})" if r.note else ""
        lines.append(
            f"{r.n:>2}  {r.metric:<26} {r.source:<13} {r.threshold:<14} "
            f"{fmt(r.value):>10}  {gate}  {mark(r.passed)}{note}"
        )
    lines.append("-" * 78)
    lines.append(f"rows passed: {sc.n_passed}/{len(sc.rows)}")
    for n in sc.notes:
        lines.append(f"note: {n}")
    lines.append("=" * 78)
    lines.append(f"VERDICT: {sc.verdict}")
    return "\n".join(lines)
