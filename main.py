"""CLI entry point for the BTC grid trading engine.

Subcommands:
    run          single backtest -> persist run + Plotly report
    sweep        parameter grid sweep -> robustness heatmap
    walkforward  rolling out-of-sample evaluation
    montecarlo   block-bootstrap outcome distribution
    stress       regime slices, crash injection, cost sensitivity
    compare      cross-run leaderboard from the registry

Examples:
    uv run python main.py run
    uv run python main.py run --source ccxt --bars 10080
    uv run python main.py sweep
    uv run python main.py compare
"""

from __future__ import annotations

import argparse
import json

import polars as pl

from backtest.backtest import run_backtest
from backtest.data import get_data
from backtest.metrics import _hourly_returns, compute_metrics
from config import GridConfig
from eval import montecarlo, stats, stress, sweep, walkforward
from report import report
from storage import registry


def _load(args) -> tuple[pl.DataFrame, str]:
    return get_data(prefer=args.source, limit=args.bars, seed=args.seed)


def cmd_run(args) -> None:
    cfg = GridConfig(use_kelly_sizing=args.kelly, seed=args.seed)
    df, source = _load(args)
    result = run_backtest(df, cfg)
    metrics = compute_metrics(result.state_log, result.trade_log, df, cfg)
    metrics["fill_rate"] = result.fill_rate

    # Significance context on the headline Sharpe.
    hourly = _hourly_returns(result.state_log)
    std = float(hourly.std(ddof=1)) if hourly.len() > 1 else 0.0
    per_obs_sr = float(hourly.mean()) / std if std > 0 else 0.0
    metrics["sortino"] = stats.sortino_ratio(hourly)
    metrics["calmar"] = stats.calmar_ratio(
        metrics["total_return_pct"], metrics["max_drawdown_pct"]
    )
    metrics["psr_vs_zero"] = stats.probabilistic_sharpe_ratio(per_obs_sr, hourly.len())

    run_id = registry.save_run(cfg, df, result.state_log, result.trade_log, metrics, source)
    report_path = registry.run_dir(run_id) / "report.html"
    report.build_run_report(
        result.state_log, result.trade_log, df, metrics, report_path,
        title=f"BTC Grid Backtest [{run_id}]",
    )

    print(f"\nrun_id: {run_id}   (source: {source})")
    print(json.dumps(metrics, indent=2, default=str))
    print(f"\nreport: {report_path}")


def cmd_sweep(args) -> None:
    cfg = GridConfig(seed=args.seed)
    df, _ = _load(args)
    sweep_df = sweep.run_sweep(df, cfg, metric=args.metric)
    run_id = registry.make_run_id(cfg, kind="sweep")
    out = registry.run_dir(run_id)
    out.mkdir(parents=True, exist_ok=True)
    sweep_df.write_parquet(out / "sweep.parquet")
    keys = list(sweep.DEFAULT_GRID)
    report_path = out / "report.html"
    report.build_sweep_report(sweep_df, x=keys[0], y=keys[1], z=args.metric, out_path=report_path)
    print(sweep_df)
    print(f"\nsweep run_id: {run_id}\nreport: {report_path}")


def cmd_walkforward(args) -> None:
    cfg = GridConfig(seed=args.seed)
    df, _ = _load(args)
    wf = walkforward.run_walkforward(df, cfg, n_folds=args.folds)
    print(wf.folds)
    print("\nOOS summary:")
    print(json.dumps(wf.oos_summary, indent=2))


def cmd_montecarlo(args) -> None:
    cfg = GridConfig(seed=args.seed)
    df, _ = _load(args)
    mc = montecarlo.run_montecarlo(df, cfg, n_paths=args.paths)
    run_id = registry.make_run_id(cfg, kind="montecarlo")
    out = registry.run_dir(run_id)
    out.mkdir(parents=True, exist_ok=True)
    mc.samples.write_parquet(out / "mc_samples.parquet")
    report_path = out / "report.html"
    report.build_montecarlo_report(mc.samples, report_path)
    print(json.dumps(mc.summary, indent=2))
    print(f"\nmontecarlo run_id: {run_id}\nreport: {report_path}")


def cmd_stress(args) -> None:
    cfg = GridConfig(seed=args.seed)
    df, _ = _load(args)
    print("=== Regime slices ===")
    print(stress.evaluate_regimes(df, cfg))
    print("\n=== Cost sensitivity ===")
    print(stress.cost_sensitivity(df, cfg))
    print("\n=== Crash injection ===")
    crashed = stress.inject_crash(df)
    res = run_backtest(crashed, cfg)
    m = compute_metrics(res.state_log, res.trade_log, crashed, cfg)
    print(json.dumps(
        {k: m[k] for k in ("total_return_pct", "max_drawdown_pct", "n_round_trips")},
        indent=2,
    ))


def cmd_compare(args) -> None:
    board = registry.compare_runs(
        metric_keys=["total_return_pct", "annualised_sharpe", "max_drawdown_pct", "fill_rate"]
    )
    if board.is_empty():
        print("no runs recorded yet -- run `main.py run` first")
        return
    print(board)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BTC grid trading engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--source", choices=["synthetic", "ccxt"], default="synthetic")
        sp.add_argument("--bars", type=int, default=60 * 24 * 7, help="number of 1-min bars")
        sp.add_argument("--seed", type=int, default=42)

    r = sub.add_parser("run"); common(r)
    r.add_argument("--kelly", action="store_true", help="use Kelly-fractional sizing")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("sweep"); common(s)
    s.add_argument("--metric", default="total_return_pct")
    s.set_defaults(func=cmd_sweep)

    w = sub.add_parser("walkforward"); common(w)
    w.add_argument("--folds", type=int, default=4)
    w.set_defaults(func=cmd_walkforward)

    m = sub.add_parser("montecarlo"); common(m)
    m.add_argument("--paths", type=int, default=200)
    m.set_defaults(func=cmd_montecarlo)

    st = sub.add_parser("stress"); common(st)
    st.set_defaults(func=cmd_stress)

    c = sub.add_parser("compare")
    c.set_defaults(func=cmd_compare)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
