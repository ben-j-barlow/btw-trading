"""Central configuration for the BTC grid trading engine.

All tunable parameters live here in a single immutable dataclass so that runs are
fully described by (config + data + seed). Nothing else in the codebase holds global
state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GridConfig:
    """Strategy + backtest parameters.

    Vol-unit convention (IMPORTANT):
        ``sigma`` produced by ``core.vol`` and the ``vol_floor`` threshold are both kept
        in the SAME unit -- *annualised* return volatility (e.g. 0.6 == 60%/yr). The spec
        text and the original config default disagreed on units; we resolve it by making
        the unit explicit here and comparing like-for-like. See README / plan "Known
        Modeling Notes".
    """

    # --- Capital & grid geometry ---
    total_cash: float = 10_000.0        # USD budget deployed across the grid
    n_levels: int = 10                  # grid levels on each side
    delta: float = 0.015               # fractional grid spacing (1.5%)

    # --- Avellaneda-Stoikov ---
    gamma: float = 0.1                  # risk aversion
    kappa: float = 1.5                  # order arrival rate (spread term)

    # --- Volatility estimation / filter (annualised units) ---
    vol_window_mins: int = 30           # rolling realised-vol lookback
    vol_floor: float = 0.05            # suspend quoting below this annualised vol
    minutes_per_year: float = 365.0 * 24.0 * 60.0  # annualisation factor for 1-min bars

    # --- Session / time decay ---
    session_hours: float = 24.0         # T for the A-S (T - t) decay window

    # --- Costs & execution realism ---
    fee_rate: float = 0.001            # 0.1% taker fee per side
    slippage_bps: float = 1.0          # adverse slippage applied to each fill (bps)

    # --- Fill model ---
    # "touch": a resting order fills the moment a candle's range reaches its price (+ adverse
    #          slippage, taker fee). Optimistic upper bound -- assumes you are always filled.
    # "pessimistic": the candle must trade *through* the limit by ``fill_through_bps`` before
    #          it fills (a deterministic proxy for queue position / no-fill risk); fills land
    #          at the limit price (no adverse slippage -- you are the maker) and pay
    #          ``maker_fee_rate``. Use this for the live-readiness scorecard.
    fill_model: str = "touch"          # "touch" | "pessimistic"
    fill_through_bps: float = 2.0      # pessimistic: required trade-through past the limit
    maker_fee_rate: float = 0.0002     # pessimistic: maker fee per side (grid orders rest)

    # --- Rebalancing ---
    rebalance_threshold: float = 0.02   # recentre grid if |mid - centre|/centre > this

    # --- Sizing ---
    kelly_decay: float = 0.85           # deeper levels get smaller tranches
    kelly_fraction: float = 0.15        # fraction of remaining cash per Kelly tranche
    use_kelly_sizing: bool = False      # False -> uniform tranche_size = cash/(2n)

    # --- Inventory bootstrap ---
    seed_inventory_frac: float = 0.0    # 0.0 == start flat (cash only, long-only)

    # --- Reproducibility ---
    seed: int = 42                      # RNG seed for synthetic data / bootstrap

    def tranche_size(self) -> float:
        """Uniform per-level cash tranche: total_cash / (2 * n_levels)."""
        return self.total_cash / (2 * self.n_levels)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GridConfig":
        fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in fields})
