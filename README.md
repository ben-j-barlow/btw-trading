# BTC Grid Trading Engine

A Bitcoin grid trading engine that deploys a finite cash budget across a **geometric
price grid**, with **Avellaneda-Stoikov (A-S) inventory skew** recentring the grid each
rebalance. It buys slowly on declines and sells slowly on rises, targeting mean reversion
over an hours-to-days horizon.

This is a **research / backtest implementation**. It is structured so that live exchange
connectivity can be added later via a thin adapter — the only simulation boundaries are
marked with `# LIVE HOOK:` comments (concentrated in `engine/orders.py` and the fill
check in `engine/engine.py`).

> Built to **earn trust before risking capital**: a single backtest number is not
> evidence, so the codebase ships with a full validation framework (out-of-sample
> walk-forward, parameter sweeps, Monte Carlo bootstrap, stress/regime tests, and
> data-snooping-aware significance stats) and a reproducible run store.

## Quick start

```bash
uv run python main.py run            # single backtest (synthetic data, offline)
uv run python main.py run --source ccxt --bars 10080 --fill-model pessimistic  # real, maker fills
uv run python main.py sweep          # parameter robustness heatmap + summary
uv run python main.py walkforward    # rolling out-of-sample evaluation (G1)
uv run python main.py montecarlo     # bootstrap outcome distribution + CIs
uv run python main.py significance   # Deflated Sharpe vs data-snooping benchmark (G2)
uv run python main.py stress         # regime slices, crash injection, cost/breakeven
uv run python main.py scorecard      # aggregate the ladder -> GO / CONTINGENT / NO-GO verdict
uv run python main.py compare        # cross-run leaderboard from the registry
uv run pytest -q                     # test suite
```

Every `run`/`sweep`/`montecarlo` persists to `runs/<run_id>/` (config, metrics, fingerprint,
Parquet logs, interactive `report.html`) and indexes the run in `runs/registry.db`.

## Strategy (math)

- **Geometric grid** — `buy[k] = centre·(1-δ)^k`, `sell[k] = centre·(1+δ)^k`, k = 1..n.
- **A-S reservation price** — `r = mid - inventory·γ·σ²·(T-t)`; the grid is recentred on `r`.
- **A-S optimal spread** — `γ·σ²·(T-t) + (2/γ)·log(1+γ/κ)`; half of it offsets the
  innermost quotes from `r`.
- **Vol filter** — quoting is suspended when rolling annualised σ falls below `vol_floor`
  (in low vol, fee drag exceeds grid profit).
- **Sizing** — uniform tranche `cash/(2n)`, or optional Kelly-fractional
  `remaining·f·decay^k` (`--kelly`).
- **Fill model** — `touch` (default; fills on any price touch, taker fee — optimistic) or
  `pessimistic` (`--fill-model pessimistic`: price must trade *through* the limit by
  `fill_through_bps`, fills at the limit with a `maker_fee_rate`). Gate live-readiness on the
  pessimistic model.

All parameters live in `config.py` (`GridConfig`). The strategy starts **flat**
(100% cash, long-only): sell levels activate only once dips have built inventory.

## Layout

```
config.py            GridConfig — all parameters
core/                grid, vol, avellaneda, inventory (FIFO), sizing
engine/              orders (live-swap boundary), rebalancer, engine (tick loop)
backtest/            data (ccxt + synthetic + loader), backtest runner, metrics
eval/                walkforward, sweep, montecarlo, stats (deflated Sharpe), stress
storage/             fingerprint (hashes/versions), registry (SQLite + Parquet)
report/              interactive Plotly HTML reports
tests/               one module per component (incl. no-lookahead & determinism)
```

## How trust is built

| Concern | Mechanism |
|---|---|
| Self-deception in fills | conservative *cross* fills, explicit fees + slippage, **no-lookahead test** |
| Overfitting | **walk-forward** in-sample optimise → out-of-sample evaluate |
| Fragile parameters | **sweeps** → robustness heatmaps (trust plateaus, not peaks) |
| Single lucky path | **Monte Carlo** block-bootstrap → distributions + confidence intervals |
| Data snooping | **Deflated / Probabilistic Sharpe** (Bailey & López de Prado) |
| Regime dependence | **stress**: bull/bear/chop slices, crash injection, fee breakeven |
| Reproducibility | every run fingerprinted (config/data hashes, seed, lib versions); determinism test |

## Modeling notes

- **Vol units** — `σ` and `vol_floor` are both **annualised** return vol and compared
  like-for-like (the original spec text and default disagreed; resolved here explicitly).
- **A-S skew scaling** — the inventory skew is in price units only if `γ`/`σ` are scaled
  consistently; with annualised return-vol and BTC-count inventory the raw skew is small
  relative to a ~$60k price, so `γ` is the dial for skew magnitude. The formula is
  implemented exactly as specified, with the scaling kept explicit.

## Going live (later)

Implement an `exchange/` adapter exposing the same surface as `engine/orders.OrderBook`
(place / cancel / open / poll-fills) against CCXT, and replace the candle-cross fill check
in `engine/engine.py`. Nothing else should need to change.

*Note: on a freshly `uv init`'d repo with no commits, importing `ccxt` prints a harmless
`fatal: bad revision 'HEAD'` to stderr (its git version probe); it disappears after the
first commit.*
