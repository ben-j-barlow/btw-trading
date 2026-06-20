"""Price-triggered rebalance decision.

The grid is recentred (onto the A-S reservation price) only when the mid has drifted far
enough from the current grid centre, to avoid churning orders -- and fees -- on every bar.
"""

from __future__ import annotations


def should_rebalance(mid: float, grid_centre: float, threshold: float) -> bool:
    """True if ``|mid - grid_centre| / grid_centre`` exceeds ``threshold``."""
    if grid_centre <= 0:
        return True
    return abs(mid - grid_centre) / grid_centre > threshold
