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
from eval import montecarlo, scorecard, significance, stats, stress, sweep, walkforward
from report import report
from storage import registry


def _load(args) -> tuple[pl.DataFrame, str]:
    return get_data(prefer=args.source, limit=args.bars, seed=args.seed)


def _base_config(args, **overrides) -> GridConfig:
    """Build a GridConfig from the common CLI args plus per-command overrides."""
    return GridConfig(seed=args.seed, fill_model=args.fill_model, **overrides)


def cmd_run(args) -> None:
    cfg = _base_config(args, use_kelly_sizing=args.kelly)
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
    report_path = registry.run_dir(run_id, "run") / "report.html"
    report.build_run_report(
        result.state_log, result.trade_log, df, metrics, report_path,
        title=f"BTC Grid Backtest [{run_id}]",
    )

    print(f"\nrun_id: {run_id}   (source: {source})")
    print(json.dumps(metrics, indent=2, default=str))
    print(f"\nreport: {report_path}")

    if args.seeds > 1:
        _multi_seed_smoke(args, cfg)


def _multi_seed_smoke(args, base_cfg: GridConfig) -> None:
    """Non-gating synthetic robustness: re-run over N seeds and report mean +/- std.

    Synthetic data can never satisfy a readiness gate; this only flags whether the headline
    result is anchored on a single lucky seed.
    """
    import statistics
    from dataclasses import replace

    returns, sharpes = [], []
    for s in range(args.seeds):
        df, _ = get_data(prefer="synthetic", limit=args.bars, seed=base_cfg.seed + s)
        res = run_backtest(df, replace(base_cfg, seed=base_cfg.seed + s))
        m = compute_metrics(res.state_log, res.trade_log, df, base_cfg)
        returns.append(m["total_return_pct"])
        sharpes.append(m["annualised_sharpe"])

    def _ms(xs):
        return {"mean": statistics.fmean(xs),
                "std": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
                "min": min(xs), "max": max(xs)}

    print(f"\n=== Multi-seed smoke ({args.seeds} synthetic seeds) ===")
    print(json.dumps({"total_return_pct": _ms(returns),
                      "annualised_sharpe": _ms(sharpes)}, indent=2))


def cmd_sweep(args) -> None:
    cfg = _base_config(args)
    df, source = _load(args)
    sweep_df = sweep.run_sweep(df, cfg, metric=args.metric)
    summary = sweep.summarise(sweep_df, metric=args.metric, config=cfg)
    run_id = registry.save_summary(cfg, df, summary, source, kind="sweep")
    out = registry.run_dir(run_id, "sweep")
    sweep_df.write_parquet(out / "sweep.parquet")
    keys = list(sweep.DEFAULT_GRID)
    report_path = out / "report.html"
    report.build_sweep_report(sweep_df, x=keys[0], y=keys[1], z=args.metric, out_path=report_path)
    print(sweep_df)
    print("\nrobustness summary:")
    print(json.dumps(summary, indent=2))
    print(f"\nsweep run_id: {run_id}\nreport: {report_path}")


def cmd_walkforward(args) -> None:
    cfg = _base_config(args)
    df, source = _load(args)
    wf = walkforward.run_walkforward(df, cfg, n_folds=args.folds)
    run_id = registry.save_summary(cfg, df, wf.oos_summary, source, kind="walkforward")
    print(wf.folds)
    print("\nOOS summary:")
    print(json.dumps(wf.oos_summary, indent=2))
    print(f"\nwalkforward run_id: {run_id}")


def cmd_montecarlo(args) -> None:
    cfg = _base_config(args)
    df, source = _load(args)
    mc = montecarlo.run_montecarlo(df, cfg, n_paths=args.paths)
    # Flatten the nested {metric: {stat: value}} summary so it lives in one registry row.
    flat = {
        f"{col}__{stat}": val
        for col, stat_dict in mc.summary.items()
        for stat, val in stat_dict.items()
    }
    run_id = registry.save_summary(cfg, df, flat, source, kind="montecarlo")
    out = registry.run_dir(run_id, "montecarlo")
    mc.samples.write_parquet(out / "mc_samples.parquet")
    report_path = out / "report.html"
    report.build_montecarlo_report(mc.samples, report_path)
    print(json.dumps(mc.summary, indent=2))
    print(f"\nmontecarlo run_id: {run_id}\nreport: {report_path}")


def cmd_stress(args) -> None:
    cfg = _base_config(args)
    df, source = _load(args)
    regimes = stress.evaluate_regimes(df, cfg)
    costs = stress.cost_sensitivity(df, cfg)
    breakeven = stress.breakeven_fee(df, cfg)
    crashed = stress.inject_crash(df)
    res = run_backtest(crashed, cfg)
    cm = compute_metrics(res.state_log, res.trade_log, crashed, cfg)

    print("=== Regime slices ===")
    print(regimes)
    print("\n=== Cost sensitivity ===")
    print(costs)
    print(f"\nbreakeven fee (excess return -> 0): {breakeven}")
    print("\n=== Crash injection ===")
    print(json.dumps(
        {k: cm[k] for k in ("total_return_pct", "max_drawdown_pct", "n_round_trips")},
        indent=2,
    ))

    # Persist the scorecard-relevant figures: breakeven fee, worst regime DD, crash DD.
    worst_regime_dd = float(regimes["max_drawdown_pct"].max()) if regimes.height else 0.0
    summary = {
        "breakeven_fee": breakeven,
        "worst_regime_max_drawdown_pct": worst_regime_dd,
        "crash_max_drawdown_pct": cm["max_drawdown_pct"],
        "crash_total_return_pct": cm["total_return_pct"],
    }
    run_id = registry.save_summary(cfg, df, summary, source, kind="stress")
    print(f"\nstress run_id: {run_id}")


def cmd_significance(args) -> None:
    """G2: Deflated Sharpe for the headline config, using the sweep's trial statistics."""
    cfg = _base_config(args)
    df, source = _load(args)
    sweep_df = sweep.run_sweep(df, cfg, metric="annualised_sharpe")
    sweep_summary = sweep.summarise(sweep_df, metric="annualised_sharpe", config=cfg)
    res = run_backtest(df, cfg)
    sig = significance.compute_run_significance(res.state_log, sweep_summary, cfg)
    run_id = registry.save_summary(cfg, df, sig, source, kind="significance")
    print(json.dumps(sig, indent=2))
    print(f"\nsignificance run_id: {run_id}")


def cmd_scorecard(args) -> None:
    sc = scorecard.build_scorecard(target_run_id=args.run_id, run_tests=not args.no_tests)
    print(scorecard.format_scorecard(sc))
    metrics = {
        "verdict": sc.verdict,
        "n_passed": sc.n_passed,
        "data_source": sc.data_source,
        "is_real_data": sc.is_real_data,
        "anchor_run_id": sc.anchor_run_id,
        **{f"row_{r.n:02d}_{r.metric.replace(' ', '_')}": r.passed for r in sc.rows},
    }
    run_id = registry.save_scorecard(metrics, sc.data_source or "", sc.data_hash or "")
    report_path = registry.run_dir(run_id, "scorecard") / "report.html"
    report.build_scorecard_report(sc, report_path)
    print(f"\nscorecard run_id: {run_id}\nreport: {report_path}")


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
        sp.add_argument(
            "--fill-model", choices=["touch", "pessimistic"], default="touch",
            dest="fill_model",
            help="touch (optimistic) or pessimistic (maker fills, trade-through required)",
        )

    r = sub.add_parser("run"); common(r)
    r.add_argument("--kelly", action="store_true", help="use Kelly-fractional sizing")
    r.add_argument("--seeds", type=int, default=1,
                   help="synthetic smoke test: average headline metrics over N seeds")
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

    sg = sub.add_parser("significance"); common(sg)
    sg.set_defaults(func=cmd_significance)

    sc = sub.add_parser("scorecard")
    sc.add_argument("--run-id", default=None,
                    help="anchor run whose data_hash selects the stages to aggregate")
    sc.add_argument("--no-tests", action="store_true",
                    help="skip the pytest correctness gate (S0)")
    sc.set_defaults(func=cmd_scorecard)

    c = sub.add_parser("compare")
    c.set_defaults(func=cmd_compare)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
