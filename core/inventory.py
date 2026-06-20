"""Cash / BTC / PnL tracking with FIFO lot matching.

Buys push a lot onto a FIFO queue. Sells pop lots oldest-first to compute realised PnL
and per-round-trip holding time. The strategy is long-only (start flat): a sell can only
consume BTC that has actually been bought, so sells are capped at the current holding by
the caller (see ``engine``).

PnL conventions:
  * realised_pnl -- sum of (sell_proceeds - matched_buy_cost) over closed round-trips,
    net of the fees attached to both legs.
  * fees_paid    -- cumulative fees across all fills.
  * unrealised   -- open lots marked to the current mid (cost basis vs market).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Lot:
    qty: float          # BTC quantity remaining in this lot
    price: float        # fill price (USD/BTC)
    ts: datetime        # fill timestamp
    fee_per_unit: float  # buy-side fee allocated per BTC, for net round-trip PnL


@dataclass
class RoundTrip:
    qty: float
    buy_price: float
    sell_price: float
    buy_ts: datetime
    sell_ts: datetime
    pnl: float          # net of both legs' fees
    holding_secs: float


@dataclass
class InventoryState:
    """Mutable account state for a single backtest run."""

    cash: float
    btc: float = 0.0
    fees_paid: float = 0.0
    realised_pnl: float = 0.0
    lots: deque[Lot] = field(default_factory=deque)
    round_trips: list[RoundTrip] = field(default_factory=list)

    @property
    def n_round_trips(self) -> int:
        return len(self.round_trips)

    def buy(self, qty: float, price: float, ts: datetime, fee_rate: float) -> float:
        """Execute a buy of ``qty`` BTC at ``price``. Returns the fee paid."""
        notional = qty * price
        fee = notional * fee_rate
        self.cash -= notional + fee
        self.btc += qty
        self.fees_paid += fee
        self.lots.append(Lot(qty=qty, price=price, ts=ts, fee_per_unit=fee / qty))
        return fee

    def sell(self, qty: float, price: float, ts: datetime, fee_rate: float) -> float:
        """Execute a sell of ``qty`` BTC at ``price``, matching lots FIFO.

        Caller must ensure ``qty <= self.btc`` (long-only). Returns the fee paid.
        """
        if qty > self.btc + 1e-12:
            raise ValueError(f"cannot sell {qty} BTC; only {self.btc} held (long-only)")

        notional = qty * price
        fee = notional * fee_rate
        sell_fee_per_unit = fee / qty
        self.cash += notional - fee
        self.btc -= qty
        self.fees_paid += fee

        remaining = qty
        while remaining > 1e-12 and self.lots:
            lot = self.lots[0]
            matched = min(remaining, lot.qty)
            gross = matched * (price - lot.price)
            legs_fee = matched * (lot.fee_per_unit + sell_fee_per_unit)
            net = gross - legs_fee
            self.realised_pnl += net
            self.round_trips.append(
                RoundTrip(
                    qty=matched,
                    buy_price=lot.price,
                    sell_price=price,
                    buy_ts=lot.ts,
                    sell_ts=ts,
                    pnl=net,
                    holding_secs=(ts - lot.ts).total_seconds(),
                )
            )
            lot.qty -= matched
            remaining -= matched
            if lot.qty <= 1e-12:
                self.lots.popleft()
        return fee

    def mark_to_market(self, mid: float) -> float:
        """Unrealised PnL of open lots at ``mid`` (cost basis vs market)."""
        return sum(lot.qty * (mid - lot.price) for lot in self.lots)

    def equity(self, mid: float) -> float:
        """Total account value: cash + BTC marked to market."""
        return self.cash + self.btc * mid
