"""Order and order-book abstraction.

This is the LIVE-SWAP BOUNDARY. In the backtest, ``OrderBook`` is a pure in-memory
container and fills are decided by the engine against OHLCV candles. To go live, a new
``exchange/`` adapter implements the same surface (place/cancel/open/poll) against real
CCXT calls; nothing outside this module and the engine's fill check should need to change.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"


@dataclass
class Order:
    """A single resting grid order."""

    side: Side
    level_index: int        # zero-based grid depth (0 == innermost)
    price: float            # limit price (USD/BTC)
    size_usd: float         # cash tranche allocated to this order
    status: OrderStatus = OrderStatus.PENDING
    placed_ts: datetime | None = None
    filled_ts: datetime | None = None
    fill_price: float | None = None
    id: int = field(default_factory=lambda: next(_ORDER_IDS))


_ORDER_IDS = itertools.count(1)


class OrderBook:
    """In-memory resting orders for the backtest.

    Tracks lifetime counters (placed / filled / cancelled) used downstream for the
    fill-rate metric.
    """

    def __init__(self) -> None:
        self._orders: dict[int, Order] = {}
        self.n_placed: int = 0
        self.n_filled: int = 0
        self.n_cancelled: int = 0

    # --- LIVE HOOK: place_order -> real exchange create_limit_order ---
    def place(self, order: Order, ts: datetime) -> Order:
        order.status = OrderStatus.PENDING
        order.placed_ts = ts
        self._orders[order.id] = order
        self.n_placed += 1
        return order

    # --- LIVE HOOK: cancel_order -> real exchange cancel_order ---
    def cancel(self, order_id: int) -> None:
        order = self._orders.get(order_id)
        if order is not None and order.status == OrderStatus.PENDING:
            order.status = OrderStatus.CANCELLED
            self.n_cancelled += 1
            del self._orders[order_id]

    def cancel_all(self) -> None:
        for oid in list(self._orders):
            self.cancel(oid)

    # --- LIVE HOOK: fetch_open_orders -> real exchange fetch_open_orders ---
    def pending(self) -> list[Order]:
        return [o for o in self._orders.values() if o.status == OrderStatus.PENDING]

    def mark_filled(self, order: Order, price: float, ts: datetime) -> None:
        order.status = OrderStatus.FILLED
        order.fill_price = price
        order.filled_ts = ts
        self.n_filled += 1
        self._orders.pop(order.id, None)

    @property
    def fill_rate(self) -> float:
        return self.n_filled / self.n_placed if self.n_placed else 0.0
