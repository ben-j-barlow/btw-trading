# BTC Grid Strategy — Testing & Live-Readiness Plan

> Scope: validate the Avellaneda–Stoikov inventory-skew grid engine in this repo, quantify
> whether its edge is real (not curve-fit or path-luck), find where it breaks, and produce a
> go / no-go / contingent decision for live capital.
>
> Grounding: every stage maps to a `main.py` subcommand
> (`run`, `sweep`, `walkforward`, `montecarlo`, `significance`, `stress`, `scorecard`,
> `compare`). Each stage persists its scorecard metrics to the registry; `scorecard` reads
> them back and emits the verdict. **All thresholds in this document live in one place —
> `eval/scorecard.py::ReadinessThresholds` — which is the source of truth the `scorecard`
> command actually enforces.**

---

## 0. The two tests that gate live trading

Everything else is supporting evidence. **Capital is gated on exactly these two**, both on
**real CCXT data**, not synthetic:

| Gate | Test | Pass bar | Why it gates |
|------|------|----------|--------------|
| **G1 — Out-of-sample edge** | Walk-forward (`walkforward`) | ≥75% of folds OOS-profitable **and** mean OOS Sharpe ≥ 1.0 **and** OOS return ≥ 0.5× in-sample return | OOS performance is the only number that isn't curve-fit. In-sample fit is free. |
| **G2 — Statistical significance** | Deflated Sharpe Ratio (`significance`) | DSR ≥ 0.95 | Grid strategies trivially manufacture a high Sharpe by trying parameters. DSR is P(true SR > the Sharpe you'd expect from luck *given how many configs you tried*). Without it, a pretty Sharpe means nothing. |

If either fails → **no-go**. If both pass but stress/cost tests are marginal → **contingent**.

---

## 1. Test execution roadmap (ordered, with dependencies)

Stages are ordered so cheap correctness checks fail fast before expensive statistical runs.
Each stage lists its dependency.

```
S0 Correctness ──► S1 Baseline ──► S2 Cost ──► S3 Sweep ──┬─► S4 Walk-forward (G1)
                                                          ├─► S6 Deflated Sharpe (G2)   [needs S3 trial stats]
                                   S1 ───────────────────►└─► S5 Monte Carlo
S1 ──► S7 Regime & crash stress ──► S8 Edge cases ──► S9 Decision brief + scorecard
```

### S0 — Correctness & invariants *(no dependency)*
Prove the model is implemented right before trusting any number it produces.
- `pytest` — full suite green.
- **Determinism:** two `run --seed 42` produce byte-identical equity curves.
- **Accounting identity:** every `state_log` row satisfies `equity == cash + btc*mid` and
  `realised_pnl` reconciles with summed round-trip PnL minus fees.
- **No look-ahead:** fills at bar *i* use only `high[i]/low[i]` — regression test
  `tests/test_engine.py::test_no_lookahead`.
- **Long-only invariant:** `btc >= 0` on every bar; no sell exceeds held BTC
  (`test_long_only_cannot_oversell`).
- **Vol filter:** when `sigma < vol_floor`, `quoting == False` and zero resting orders
  (`test_no_orders_while_below_vol_floor`).
- **Accounting identity:** `|equity − (cash + btc·mid)| < 1e-6` every bar
  (`test_accounting_identity_holds_every_bar`).

The `scorecard` command runs `pytest` and reports these as S0 gate rows 1–3 and 23.

### S1 — Baseline backtest *(needs S0)*
`uv run python main.py run` on **both** sources:
- synthetic smoke: `run --seeds 20` (averages headline metrics over 20 seeds, mean ± std).
- real: `run --source ccxt --bars <≥90d of 1m> --fill-model pessimistic`

Sanity only — **not** a go signal. Establishes the headline metrics object and the
buy-&-hold benchmark for the rest of the ladder.

### S2 — Cost / breakeven sensitivity *(needs S1)*
`uv run python main.py stress` → cost-sensitivity table. Grid strategies die on costs;
this finds the fee level where the edge crosses zero.

### S3 — Parameter robustness sweep *(needs S1)*
`uv run python main.py sweep --metric annualised_sharpe`. Tells you whether profit sits on
a **plateau** (trustworthy) or a **single spike** (overfit). Also produces the
**Sharpe variance across trials** and **trial count** that G2 needs.

### S4 — Walk-forward OOS — **GATE G1** *(needs S3 to confirm the opt-grid is sane)*
`uv run python main.py walkforward --folds 5 --source ccxt`. Re-optimises gamma/delta per
fold in-sample, evaluates frozen params on the next unseen window.

### S5 — Monte Carlo bootstrap *(needs S1)*
`uv run python main.py montecarlo --paths 1000` (raise from default 200 for tight CIs).
Distribution of outcomes under resampled paths → path-luck quantification.

### S6 — Deflated Sharpe — **GATE G2** *(needs S3 trial stats)*
`uv run python main.py significance --source ccxt`. Runs a sweep for `n_trials`/`sr_variance`,
then feeds the headline run's per-obs SR, `n_obs`, skew/kurtosis into
`stats.deflated_sharpe_ratio` (`eval/significance.py`). Persists a `significance` row.

### S7 — Regime & crash stress *(needs S1)*
`uv run python main.py stress` → bull/bear/chop slices + 30% crash injection. Finds the
grid's classic failure mode: sustained trends bleed the losing side.

### S8 — Edge cases *(needs S7)*
Vol spike, dead/low-vol market, data gaps/halt, single large jump, fee shock. Graceful
degradation, not profit.

### S9 — Decision brief + scorecard *(needs all)*
`uv run python main.py scorecard` aggregates the latest run/sweep/walkforward/montecarlo/
significance/stress rows sharing one data fingerprint, scores every row in §4 against
`ReadinessThresholds`, and prints the GO / CONTINGENT / NO-GO verdict + an HTML report.
Gates can only pass on real CCXT data. Then write the one-pager (§5).

---

## 2. Acceptance criteria per test (quantitative thresholds)

> Thresholds are deliberately strict and assume **real-data, after-cost** numbers. Synthetic
> runs use the same thresholds only as smoke tests, never as evidence for go-live.

### S0 — Correctness
| Check | Pass |
|-------|------|
| pytest | 100% pass, 0 errors |
| Determinism | identical metrics across two seeded runs (exact float match) |
| Accounting identity | `|equity − (cash + btc·mid)| < 1e-6` every bar |
| Long-only | `min(btc) ≥ 0`; no sell qty > held |
| Vol-filter | 0 orders while `sigma < vol_floor` |
| Null edge | flat price, 0 fee → `|total_return_pct| < 0.01` |

**Reveals:** the engine is correct and reproducible. **Doesn't reveal:** anything about edge.

### S1 — Baseline (smoke gate, not go-live)
| Metric | Pass (real data) |
|--------|------------------|
| `total_return_pct` | > 0 |
| `excess_return_pct` (vs buy-&-hold) | > 0 |
| `fill_rate` | 0.20 – 0.90 (outside → grid mis-sized or unrealistic) |
| `inventory_utilisation` | < 0.85 (≈1.0 = pinned/stuck inventory) |
| `max_drawdown_pct` | < 25% |
| `n_round_trips` | ≥ 100 over 90d (enough samples to be statistically meaningful) |

**Reveals:** it runs, trades, and isn't obviously broken. **Doesn't reveal:** robustness or significance — a single backtest is one draw from a noisy process.

### S2 — Cost sensitivity
| Check | Pass |
|-------|------|
| Net-positive at modeled fee (0.001) | excess_return > 0 |
| **Breakeven fee** | ≥ 0.002 (≥2× the fee you'll actually pay) |
| Margin at realistic maker fee (~0.0002–0.00075) | excess return ≥ 0.5× buy-&-hold |

**Reveals:** cost robustness. **Doesn't reveal:** that the *modeled* cost is realistic — see fill-realism gap in §3/§S2-fail. A thin breakeven margin is the most common grid killer.

### S3 — Sweep
| Check | Pass |
|-------|------|
| Profitable cells | ≥ 60% of grid positive |
| Plateau, not spike | best cell's 4-neighbour mean ≥ 0.7× best cell |
| Default config rank | within top 40% of cells (not perched on the peak) |

**Reveals:** overfit fragility. **Doesn't reveal:** OOS performance (every cell is in-sample).

### S4 — Walk-forward — **GATE G1**
| Metric (from `oos_summary`) | Pass |
|------|------|
| `frac_oos_profitable` | ≥ 0.75 (≥ 4 of 5 folds) |
| `mean_oos_sharpe` | ≥ 1.0 |
| `worst_oos_return_pct` | ≥ −10% |
| OOS/IS decay | `mean_oos_return ≥ 0.5 × mean_is_metric` |

**Reveals:** genuine out-of-sample edge after honest re-optimisation. **Doesn't reveal:** significance under multiple testing (that's G2), or behaviour in regimes absent from the data.

### S5 — Monte Carlo (1000 paths)
| Metric | Pass |
|--------|------|
| `total_return_pct.prob_positive` | ≥ 0.95 |
| `total_return_pct.ci_lower_5pct` | > −5% |
| `annualised_sharpe.median` | ≥ 1.0 |
| `max_drawdown_pct` 95th pct | < 30% |

**Reveals:** path-dependence / luck of one realisation. **Doesn't reveal:** regime change — the block bootstrap resamples the *same* history, so it cannot produce a regime the data never contained.

### S6 — Deflated Sharpe — **GATE G2**
| Metric | Pass |
|--------|------|
| `deflated_sharpe_ratio` (vs multiple-testing benchmark) | ≥ 0.95 |
| `psr_vs_zero` (existing, weaker check) | ≥ 0.95 |

**Reveals:** the Sharpe survives a data-snooping correction sized to how many configs you tried. **Doesn't reveal:** whether the data itself is representative.

### S7 — Regime & crash
| Scenario | Pass |
|----------|------|
| Each of bull / bear / chop | equity stays > 0; `max_drawdown_pct` < 35%; `inventory_utilisation` < 0.95 |
| Trending regimes (bull & bear) | DD bounded **and** a documented inventory kill-switch level exists |
| 30% crash injection | `max_drawdown_pct` < 40%; not pinned at max inventory at end-of-path |

**Reveals:** failure modes by regime — grid's death is a sustained trend that loads up the losing side. **Doesn't reveal:** multi-day trend longer than the injected scenario.

### S8 — Edge cases
| Scenario | Pass |
|----------|------|
| Vol spike (5–10× sigma) | no crash; bounded DD; quoting suspends if past floor logic |
| Dead market (vol < floor) | strategy stands down, 0 orders, ~0 PnL |
| Data gap / missing bars | no exception; no phantom fills across the gap |
| Single 15%+ jump | no negative cash, `btc ≥ 0`, DD bounded |

**Reveals:** operational safety. **Doesn't reveal:** profitability.

---

## 3. Failure scenarios to watch for & how to interpret them

| Symptom | Likely cause | Interpretation / action |
|---------|--------------|-------------------------|
| Great synthetic, weak real | Synthetic `mu=0` GBM is a perfect grid market (mean-reverting, no trend) | **Expected.** Trust real data only. Don't tune on synthetic. |
| High Sharpe, low DSR (G2 fail) | Sharpe is an artefact of the parameter search | **No-go.** The edge is data-snooping. Reduce the search space or reject. |
| Strong IS, collapsing OOS (G1 fail) | Overfit gamma/delta | **No-go.** Widen folds; if decay persists, the plateau in S3 was illusory. |
| Sweep shows one bright cell | Fragile peak | Red flag even if that cell is profitable — you cannot reliably sit on a spike live. |
| `inventory_utilisation → 1.0` in bear slice | Grid kept buying a falling knife; sells capped (long-only) | **Core grid failure mode.** Needs a hard inventory/drawdown kill-switch before live. |
| `fill_rate` near 1.0 | Optimistic touch-fill model (no queue) | **Tooling artefact, not skill.** Real maker fills are far rarer; see fill-realism gap. |
| Breakeven fee barely above modeled fee | Edge is mostly rebate/cost-timing | Thin margin → **contingent** at best; any cost surprise wipes it. |
| MC `ci_lower_5pct` deeply negative despite positive mean | Fat left tail / path risk | Size down; the average hides ruinous draws. |
| Crash slice ends pinned at max inventory | No de-risking on sustained drops | Kill-switch mandatory. |

---

## 4. Trading Readiness Scorecard

> One row per metric. **Source** = the registry kind the `scorecard` command reads. **Gate** =
> blocks go-live if failed. `scorecard` fills Result / Verdict automatically; thresholds are
> `eval/scorecard.py::ReadinessThresholds`.

| # | Metric | Source | Threshold | Gate? |
|---|--------|--------|-----------|:----:|
| 1 | pytest pass | `pytest` | exit 0 | ✅ |
| 2 | Determinism | `pytest` | exit 0 | ✅ |
| 3 | Accounting identity | `pytest` | exit 0 | ✅ |
| 4 | total_return_pct (real) | `run` | > 0 | |
| 5 | excess_return_pct | `run` | > 0 | |
| 6 | fill_rate | `run` | 0.20–0.90 | |
| 7 | inventory_utilisation | `run` | < 0.85 | |
| 8 | max_drawdown_pct | `run` | < 25% | |
| 9 | n_round_trips (90d) | `run` | ≥ 100 | |
| 10 | breakeven fee | `stress` | ≥ 0.002 | |
| 11 | sweep % positive | `sweep` | ≥ 60% | |
| 12 | sweep plateau ratio | `sweep` | ≥ 0.70 | |
| 13 | **frac_oos_profitable** | `walkforward` | **≥ 0.75** | **✅ G1** |
| 14 | **mean_oos_sharpe** | `walkforward` | **≥ 1.0** | **✅ G1** |
| 15 | worst_oos_return_pct | `walkforward` | ≥ −10% | ✅ G1 |
| 16 | OOS/IS decay | `walkforward` | ≥ 0.5 | ✅ G1 |
| 17 | MC prob_positive | `montecarlo` | ≥ 0.95 | |
| 18 | MC return ci_lower_5pct | `montecarlo` | > −5% | |
| 19 | MC max_dd 95th pct | `montecarlo` | < 30% | |
| 20 | **Deflated Sharpe** | `significance` | **≥ 0.95** | **✅ G2** |
| 21 | Regime DD (worst) | `stress` | < 35% | |
| 22 | Crash DD | `stress` | < 40% | |
| 23 | Edge-case safety | `pytest` | exit 0 | ✅ |

**Overall verdict rule** (enforced by `scorecard.compute_verdict`):
- **GO** — all ✅ gates pass **and** ≥ 18/23 rows pass.
- **CONTINGENT** — both G1 & G2 pass but ≥1 non-gate row (esp. #10 cost margin, #21/22 regime DD) is marginal → go live at reduced size with the named contingency (e.g. kill-switch installed, maker-fee re-test).
- **NO-GO** — any ✅ gate fails.

---

## 5. One-page summary — "Should we trade this?"

**Question:** Is the edge real, repeatable, and large enough to survive costs and bad regimes?

**The evidence that decides it (two numbers):**
1. **Walk-forward out-of-sample (G1)** — on real BTC data we re-pick parameters on past
   windows and grade on the *next, unseen* window. If ≥75% of folds are profitable, mean
   OOS Sharpe ≥ 1.0, and OOS keeps ≥50% of in-sample return, the edge survives honest
   re-optimisation. This is the anti-overfit gate.
2. **Deflated Sharpe (G2)** — corrects the headline Sharpe for the fact that we tried many
   configurations. A grid strategy can always produce *some* high-Sharpe config by luck;
   DSR ≥ 0.95 says the result beats that luck threshold. This is the anti-data-snooping gate.

**Supporting evidence:** cost breakeven ≥ 2× the fee we pay; profit sits on a parameter
*plateau* not a spike; Monte Carlo shows ≥95% of resampled paths profitable; the strategy
survives bull/bear/chop slices and a 30% crash with drawdown bounded.

**What this evidence does NOT prove (state plainly to risk):**
- Synthetic results are meaningless (zero-drift GBM flatters grids) — only real-data numbers count.
- The default (`touch`) fill model is **optimistic**: a limit order fills the instant price
  touches it, no queue/no-fill risk, taker fee on a maker strategy — `fill_rate`/return are
  upper bounds. **Gate on `--fill-model pessimistic`** (trade-through + maker fees); even then,
  it is deterministic and still omits queue position and latency, so treat the pessimistic
  number as the realistic ceiling, not the floor.
- No test here covers a regime longer or sharper than what's in the data; Monte Carlo
  resamples the same history and cannot invent a new regime.

**Recommendation framing for stakeholders / risk:**
> "G1 and G2 both pass on 12+ months of real data → the edge is out-of-sample real and
> statistically distinguishable from search luck. **Contingent** on (a) a pessimistic-fill
> re-test before sizing up, and (b) an inventory/drawdown kill-switch, since the only
> demonstrated failure mode is sustained trend loading the long side. Recommend a 4-week
> paper/shadow phase at target params, then live at 25% size, scaling on realised vs
> backtested fill-rate parity."

---

## 6. Data ranges, sample sizes, confidence levels

| Dimension | Recommendation | Rationale |
|-----------|----------------|-----------|
| Real history | **≥ 12–18 months** 1-min BTC, spanning a bull, a bear, and a chop period (e.g. 2022 bear + 2023 chop + 2024 bull) | Walk-forward needs multiple distinct regimes per fold to be honest |
| Walk-forward folds | 5–6 (`--folds 5`), `is_frac` 0.6 | Enough OOS windows to compute `frac_oos_profitable` meaningfully |
| Monte Carlo paths | **≥ 1000** (default 200 is too few for stable 5/95 CIs) | Tighten percentile CIs |
| Synthetic seeds | ≥ 20 seeds (`run --seeds 20`), mean ± std | One seed = one draw; smoke test only |
| Round trips | ≥ 100 per evaluation window | Statistical power on per-trade stats |
| Confidence level | **95%** throughout (PSR/DSR ≥ 0.95; MC 5/95 CIs) | Standard; matches existing PSR convention |

---

## 7. Tooling status

**Closed (this plan is now executable end-to-end):**
- ✅ **Deflated Sharpe wired into the decision path (G2)** — `significance` subcommand +
  `eval/significance.py`; pulls `n_trials`/`sr_variance` from the sweep.
- ✅ **Pessimistic / realistic fill model** — `GridConfig.fill_model="pessimistic"`: trade-through
  by `fill_through_bps`, maker-fee accounting (`maker_fee_rate`), no maker slippage.
- ✅ **Multi-seed synthetic harness** — `run --seeds N`, mean ± std.
- ✅ **Per-stage registry persistence + scorecard aggregator** — every stage writes a registry
  row; `scorecard` reads them back, enforces real-data gates, emits the verdict.

**Still open (would further strengthen confidence, ranked):**
1. **Probabilistic / latency fill refinement.** The pessimistic model is deterministic
   (trade-through only); add optional partial-fill, queue-position, and latency/no-fill modeling.
2. **Widen the walk-forward opt-grid.** It optimises only `gamma`/`delta`; `n_levels` and
   `kappa` are frozen, so the overfit guard is partial.
3. **Risk-adjusted excess vs buy-&-hold.** Add an information ratio / t-stat on
   `excess_return` so "beats B&H" is significance-tested, not just sign-tested.
4. **Regime-slice continuity.** `evaluate_regimes` concatenates non-contiguous bars, creating
   timestamp gaps that reset vol warm-up and distort holding-time. Prefer contiguous
   labelled sub-periods.
5. **Stationary bootstrap option.** Random block length (vs fixed 60) better preserves
   autocorrelation structure in MC.
6. **Structural-break / out-of-distribution test.** Train on one period, test on a
   *different* period/asset to probe regime-shift robustness MC can't reach.
7. **Paper-trading / shadow harness.** No live-parity gate exists before capital; add one that
   compares realised fill-rate to backtest.
