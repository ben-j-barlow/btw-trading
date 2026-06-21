from backtest.backtest import run_backtest
from backtest.metrics import compute_metrics
from config import GridConfig
from storage import registry


def test_determinism_same_inputs_same_metrics(small_df):
    cfg = GridConfig()
    a = run_backtest(small_df, cfg)
    b = run_backtest(small_df, cfg)
    ma = compute_metrics(a.state_log, a.trade_log, small_df, cfg)
    mb = compute_metrics(b.state_log, b.trade_log, small_df, cfg)
    assert ma == mb


def test_save_and_load_round_trip(small_df, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "runs")
    cfg = GridConfig()
    res = run_backtest(small_df, cfg)
    metrics = compute_metrics(res.state_log, res.trade_log, small_df, cfg)
    metrics["fill_rate"] = res.fill_rate

    run_id = registry.save_run(cfg, small_df, res.state_log, res.trade_log, metrics, "synthetic")
    loaded = registry.load_run(run_id)

    assert loaded["config"] == cfg
    assert loaded["metrics"]["total_return_pct"] == metrics["total_return_pct"]
    assert loaded["state_log"].height == res.state_log.height
    # registry index sees the run
    board = registry.compare_runs(["total_return_pct"])
    assert run_id in board["run_id"].to_list()


def test_save_summary_round_trip(small_df, tmp_path, monkeypatch):
    """Non-run study kinds persist a registry row + JSON without per-bar Parquet logs."""
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "runs")
    cfg = GridConfig()
    summary = {"frac_oos_profitable": 0.8, "mean_oos_sharpe": 1.2}
    run_id = registry.save_summary(cfg, small_df, summary, "ccxt:BTC/USDT", kind="walkforward")

    board = registry.list_runs(kind="walkforward")
    assert run_id in board["run_id"].to_list()
    row = board.filter(board["run_id"] == run_id).row(0, named=True)
    assert row["data_source"] == "ccxt:BTC/USDT"
    import json
    assert json.loads(row["metrics_json"])["frac_oos_profitable"] == 0.8
