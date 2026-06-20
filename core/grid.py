"""Geometric grid construction and recentring.

A grid places ``n`` buy levels below a centre price and ``n`` sell levels above it,
spaced geometrically by ``delta``::

    buy_levels[k]  = centre * (1 - delta) ** k    for k = 1..n
    sell_levels[k] = centre * (1 + delta) ** k    for k = 1..n

All functions here are pure -- the grid carries no state of its own.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GridLevels:
    """Price levels for one grid placement.

    ``buy_levels[i]`` corresponds to depth ``k = i + 1`` (so index 0 is the innermost
    level, one step from the centre). The same indexing holds for ``sell_levels``.
    """

    centre: float
    buy_levels: tuple[float, ...]
    sell_levels: tuple[float, ...]

    @property
    def n(self) -> int:
        return len(self.buy_levels)


def build_levels(centre: float, delta: float, n: int) -> GridLevels:
    """Construct ``n`` geometric buy/sell levels around ``centre``."""
    if centre <= 0:
        raise ValueError(f"centre must be positive, got {centre}")
    if not 0 < delta < 1:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    buys = tuple(centre * (1 - delta) ** k for k in range(1, n + 1))
    sells = tuple(centre * (1 + delta) ** k for k in range(1, n + 1))
    return GridLevels(centre=centre, buy_levels=buys, sell_levels=sells)


def recentre(centre: float, delta: float, n: int) -> GridLevels:
    """Rebuild the grid around a new ``centre`` (typically the A-S reservation price).

    Identical to :func:`build_levels` but named to make engine call sites read clearly
    at the point where the grid is shifted onto the reservation price ``r``.
    """
    return build_levels(centre=centre, delta=delta, n=n)
