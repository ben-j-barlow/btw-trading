"""Tranche sizing: uniform and Kelly-fractional variants.

Uniform: every level gets ``total_cash / (2 * n)``.

Kelly-fractional: deeper levels get progressively smaller tranches::

    tranche_k = remaining_cash * f_kelly * decay ** k     for k = 0..n-1

This is more conservative at the extremes of the grid. ``k`` is the zero-based depth
index (0 == innermost level).
"""

from __future__ import annotations

from config import GridConfig


def uniform_tranche(total_cash: float, n: int) -> float:
    """Equal cash per level across both sides of the grid."""
    return total_cash / (2 * n)


def kelly_tranche(remaining_cash: float, k: int, f_kelly: float, decay: float) -> float:
    """Kelly-fractional tranche for depth index ``k`` (0 == innermost)."""
    return remaining_cash * f_kelly * decay**k


def tranche_sizes(config: GridConfig, remaining_cash: float) -> list[float]:
    """Per-level tranche sizes (length ``n_levels``) for one side of the grid.

    Dispatches on ``config.use_kelly_sizing``. For uniform sizing every entry is equal;
    for Kelly sizing entries decay with depth.
    """
    n = config.n_levels
    if config.use_kelly_sizing:
        return [
            kelly_tranche(remaining_cash, k, config.kelly_fraction, config.kelly_decay)
            for k in range(n)
        ]
    return [uniform_tranche(config.total_cash, n) for _ in range(n)]
