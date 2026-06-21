"""Build self-contained interactive Plotly HTML reports.

A single-run report stacks: price + grid fills, inventory, equity vs buy-and-hold,
underwater drawdown, round-trip PnL histogram, and a metrics table. Sweep and Monte
Carlo studies get their own heatmap / distribution reports.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots


def _metrics_table(metrics: dict) -> go.Table:
    rows = [(k, _fmt(v)) for k, v in metrics.items()]
    return go.Table(
        header=dict(values=["metric", "value"], fill_color="#1f2937", font=dict(color="white")),
        cells=dict(values=[[r[0] for r in rows], [r[1] for r in rows]]),
    )


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4f}"
    return str(v)


def build_run_report(
    state_log: pl.DataFrame,
    trade_log: pl.DataFrame,
    df: pl.DataFrame,
    metrics: dict,
    out_path: str | Path,
    title: str = "BTC Grid Backtest",
) -> Path:
    """Render the per-run report to ``out_path`` and return the path."""
    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=False,
        row_heights=[0.30, 0.15, 0.20, 0.15, 0.20],
        vertical_spacing=0.06,
        specs=[[{"type": "xy"}], [{"type": "xy"}], [{"type": "xy"}],
               [{"type": "xy"}], [{"type": "table"}]],
        subplot_titles=(
            "Price, reservation & fills",
            "Inventory (BTC)",
            "Equity vs buy-and-hold",
            "Drawdown (underwater)",
            "Metrics",
        ),
    )

    ts = state_log["timestamp"]

    # 1) price + reservation + fills
    fig.add_trace(go.Scatter(x=ts, y=state_log["mid"], name="mid", line=dict(color="#6b7280")), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=ts, y=state_log["reservation"], name="reservation r",
                   line=dict(color="#9333ea", dash="dot")),
        row=1, col=1,
    )
    if trade_log.height:
        buys = trade_log.filter(pl.col("side") == "buy")
        sells = trade_log.filter(pl.col("side") == "sell")
        if buys.height:
            fig.add_trace(
                go.Scatter(x=buys["ts"], y=buys["price"], mode="markers", name="buy fill",
                           marker=dict(color="#16a34a", symbol="triangle-up", size=7)),
                row=1, col=1,
            )
        if sells.height:
            fig.add_trace(
                go.Scatter(x=sells["ts"], y=sells["price"], mode="markers", name="sell fill",
                           marker=dict(color="#dc2626", symbol="triangle-down", size=7)),
                row=1, col=1,
            )

    # 2) inventory
    fig.add_trace(go.Scatter(x=ts, y=state_log["btc"], name="BTC held",
                             line=dict(color="#0ea5e9")), row=2, col=1)

    # 3) equity vs buy-and-hold
    p0 = float(df["close"][0])
    start_eq = float(state_log["equity"][0])
    bh = (df["close"] / p0 * start_eq)
    fig.add_trace(go.Scatter(x=ts, y=state_log["equity"], name="strategy equity",
                             line=dict(color="#111827")), row=3, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=bh, name="buy & hold",
                             line=dict(color="#f59e0b", dash="dash")), row=3, col=1)

    # 4) underwater drawdown
    eq = state_log["equity"]
    dd = ((eq - eq.cum_max()) / eq.cum_max() * 100.0)
    fig.add_trace(go.Scatter(x=ts, y=dd, name="drawdown %", fill="tozeroy",
                             line=dict(color="#dc2626")), row=4, col=1)

    # 5) metrics table
    fig.add_trace(_metrics_table(metrics), row=5, col=1)

    fig.update_layout(height=1400, title_text=title, showlegend=True, template="plotly_white")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def build_sweep_report(sweep_df: pl.DataFrame, x: str, y: str, z: str,
                       out_path: str | Path, title: str = "Parameter sweep") -> Path:
    """Heatmap of metric ``z`` over swept params ``x``/``y``."""
    pivot = sweep_df.pivot(values=z, index=y, on=x, aggregate_function="mean").sort(y)
    y_vals = pivot[y].to_list()
    x_vals = [c for c in pivot.columns if c != y]
    matrix = pivot.drop(y).to_numpy()
    fig = go.Figure(
        go.Heatmap(z=matrix, x=x_vals, y=y_vals, colorscale="RdYlGn",
                   colorbar=dict(title=z))
    )
    fig.update_layout(title=f"{title}: {z}", xaxis_title=x, yaxis_title=y,
                      template="plotly_white", height=600)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def build_scorecard_report(scorecard, out_path: str | Path) -> Path:
    """Render the Trading Readiness Scorecard as a coloured table + verdict banner."""
    def _mark(p):
        return "PASS" if p is True else ("FAIL" if p is False else "n/a")

    rows = scorecard.rows
    colours = {True: "#dcfce7", False: "#fee2e2", None: "#f3f4f6"}
    row_fill = [colours[r.passed] for r in rows]
    verdict_colour = {"GO": "#16a34a", "CONTINGENT": "#d97706", "NO-GO": "#dc2626"}.get(
        scorecard.verdict, "#6b7280"
    )

    table = go.Table(
        columnwidth=[24, 90, 60, 60, 50, 24, 40],
        header=dict(
            values=["#", "metric", "source", "threshold", "value", "gate", "result"],
            fill_color="#1f2937", font=dict(color="white"), align="left",
        ),
        cells=dict(
            values=[
                [r.n for r in rows],
                [r.metric for r in rows],
                [r.source for r in rows],
                [r.threshold for r in rows],
                [_fmt(r.value) for r in rows],
                ["G" if r.gate else "" for r in rows],
                [_mark(r.passed) for r in rows],
            ],
            fill_color=[row_fill],
            align="left",
        ),
    )
    fig = go.Figure(data=[table])
    note = "; ".join(scorecard.notes) if scorecard.notes else ""
    fig.update_layout(
        height=120 + 26 * len(rows),
        template="plotly_white",
        title_text=(
            f"<b>VERDICT: <span style='color:{verdict_colour}'>{scorecard.verdict}</span></b>"
            f"  ({scorecard.n_passed}/{len(rows)} passed, source: {scorecard.data_source})"
            + (f"<br><sub>{note}</sub>" if note else "")
        ),
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path


def build_montecarlo_report(samples: pl.DataFrame, out_path: str | Path,
                            title: str = "Monte Carlo bootstrap") -> Path:
    """Distribution histograms for each bootstrapped metric."""
    cols = samples.columns
    fig = make_subplots(rows=len(cols), cols=1, subplot_titles=cols, vertical_spacing=0.08)
    for i, col in enumerate(cols, start=1):
        fig.add_trace(go.Histogram(x=samples[col], name=col, nbinsx=40), row=i, col=1)
        fig.add_vline(x=float(samples[col].quantile(0.05)), line=dict(color="red", dash="dash"), row=i, col=1)
        fig.add_vline(x=float(samples[col].quantile(0.95)), line=dict(color="red", dash="dash"), row=i, col=1)
    fig.update_layout(height=320 * len(cols), title_text=title, template="plotly_white",
                      showlegend=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path
