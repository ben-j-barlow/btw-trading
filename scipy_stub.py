"""Minimal statistical helpers, so we don't pull in scipy for one function."""

from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    """Standard-normal cumulative distribution function via the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
