"""Scorecard verdict logic + the require-real-data gate."""

from __future__ import annotations

from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig
from eval import scorecard
from eval.scorecard import ReadinessThresholds, ScorecardRow, compute_verdict
from storage import registry


def _rows(n_pass, n_total, gate_pass=True, n_gates=2):
    """Build n_total rows: n_gates gate rows, the rest non-gate; n_pass of them pass."""
    rows = []
    for i in range(n_gates):
        rows.append(ScorecardRow(i, f"g{i}", "k", "t", gate=True, passed=gate_pass))
    passed_non_gate = max(0, n_pass - (n_gates if gate_pass else 0))
    for i in range(n_total - n_gates):
        rows.append(ScorecardRow(100 + i, f"r{i}", "k", "t", gate=False,
                                 passed=i < passed_non_gate))
    return rows


def test_verdict_go_when_gates_pass_and_enough_rows():
    rows = _rows(n_pass=20, n_total=23, gate_pass=True)
    verdict, n = compute_verdict(rows, ReadinessThresholds())
    assert verdict == "GO"
    assert n == 20


def test_verdict_nogo_when_a_gate_fails():
    rows = _rows(n_pass=22, n_total=23, gate_pass=False)
    verdict, _ = compute_verdict(rows, ReadinessThresholds())
    assert verdict == "NO-GO"


def test_verdict_contingent_when_gates_pass_but_too_few_rows():
    rows = _rows(n_pass=10, n_total=23, gate_pass=True)
    verdict, _ = compute_verdict(rows, ReadinessThresholds())
    assert verdict == "CONTINGENT"


def test_synthetic_data_cannot_be_go(small_df, tmp_path, monkeypatch):
    """A full ladder on synthetic data must never produce GO (gates require ccxt)."""
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "runs")
    cfg = GridConfig()
    res = run_backtest(small_df, cfg)
    metrics = compute_metrics(res.state_log, res.trade_log, small_df, cfg)
    metrics["fill_rate"] = res.fill_rate
    registry.save_run(cfg, small_df, res.state_log, res.trade_log, metrics, "synthetic")
    # A passing-looking walk-forward, but on synthetic data.
    registry.save_summary(cfg, small_df, {
        "frac_oos_profitable": 1.0, "mean_oos_sharpe": 2.0,
        "worst_oos_return_pct": 1.0, "oos_is_decay_ratio": 1.0,
    }, "synthetic", kind="walkforward")
    registry.save_summary(cfg, small_df, {"deflated_sharpe_ratio": 0.99},
                          "synthetic", kind="significance")

    sc = scorecard.build_scorecard(run_tests=False)
    assert sc.is_real_data is False
    assert sc.verdict == "NO-GO"
    assert any("synthetic" in n for n in sc.notes)
