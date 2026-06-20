"""Avellaneda-Stoikov reservation price and optimal spread.

Reservation price (skews the grid centre away from mid by inventory)::

    r = mid - inventory_btc * gamma * sigma**2 * (T - t)

Optimal spread::

    spread = gamma * sigma**2 * (T - t) + (2 / gamma) * log(1 + gamma / kappa)

NOTE on units (see plan "Known Modeling Notes"): the skew term is in price units only
if ``sigma`` and ``gamma`` are scaled consistently. With annualised return-vol and a
BTC-count inventory, the raw skew can be small relative to a ~$60k price -- tune
``gamma`` to dial the skew magnitude. We implement the formula exactly as specified and
keep the scaling explicit rather than silently fudging it.
"""

from __future__ import annotations

import math


def reservation_price(
    mid: float,
    inventory_btc: float,
    gamma: float,
    sigma: float,
    t_remaining: float,
) -> float:
    """A-S reservation price. Long inventory pushes ``r`` below ``mid`` (encourage sells)."""
    return mid - inventory_btc * gamma * sigma**2 * t_remaining


def optimal_spread(
    gamma: float,
    sigma: float,
    t_remaining: float,
    kappa: float,
) -> float:
    """A-S optimal total spread. Always positive for positive inputs."""
    return gamma * sigma**2 * t_remaining + (2.0 / gamma) * math.log(1.0 + gamma / kappa)


def half_spread(
    gamma: float,
    sigma: float,
    t_remaining: float,
    kappa: float,
) -> float:
    """Half of the optimal spread -- the innermost quote offset from ``r``."""
    return optimal_spread(gamma, sigma, t_remaining, kappa) / 2.0
