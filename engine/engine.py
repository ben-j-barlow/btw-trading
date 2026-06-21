"""Tick-by-tick grid simulation.

Per bar (1-minute OHLCV candle), following the spec pseudocode:

  1. read this bar's annualised vol (precomputed by ``core.vol``)
  2. vol filter -- if vol is null/below floor, cancel all resting orders and skip quoting
  3. compute the A-S reservation price ``r``
  4. if the mid has drifted past the rebalance threshold (or no grid yet), recentre the
     grid on ``r`` (with an A-S half-spread offset), cancel stale orders, place fresh ones
  5. check fills against the candle using a conservative *cross* rule
  6. update inventory / cash (long-only: sells capped at held BTC)
  7. append a state-log row

Grid / half-spread reconciliation (see plan "Known Modeling Notes"): the geometric grid
is centred on ``r`` (spec section 4); the innermost quotes are additionally pushed out by
the A-S half-spread, converted to a fractional offset ``half_spread / r`` so it composes
with the multiplicative ``delta`` spacing. This honours both the geometric-grid spec and
"use spread/2 as the half-spread offset from the reservation price".
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from config import GridConfig
from core import avellaneda, grid, sizing
from core.inventory import InventoryState
from engine.orders import Order, OrderBook, OrderStatus, Side
from engine.rebalancer import should_rebalance

_EPS = 1e-9


@dataclass
class EngineResult:
    state_rows: list[dict]
    trade_rows: list[dict]
    fill_rate: float
    n_placed: int
    n_filled: int


class Engine:
    """Stateful grid engine driven one candle at a time."""

    def __init__(self, config: GridConfig) -> None:
        self.cfg = config
        seed_btc = 0.0  # set on first bar once we know P0 (see run())
        self.inv = InventoryState(cash=config.total_cash, btc=seed_btc)
        self.book = OrderBook()
        self.grid_centre: float | None = None
        self.session_mins = config.session_hours * 60.0

    # ------------------------------------------------------------------ helpers
    def _fill_fee_rate(self) -> float:
        """Maker fee for resting grid orders in pessimistic mode, else the taker fee."""
        return self.cfg.maker_fee_rate if self.cfg.fill_model == "pessimistic" else self.cfg.fee_rate

    def _t_remaining(self, elapsed_mins: float) -> float:
        """Fraction of the session remaining, in [0, 1], cycling every session window."""
        within = elapsed_mins % self.session_mins
        return 1.0 - within / self.session_mins

    def _place_grid(self, centre_r: float, half_spread: float, ts) -> None:
        levels = grid.recentre(centre_r, self.cfg.delta, self.cfg.n_levels)
        hs_frac = half_spread / centre_r if centre_r > 0 else 0.0
        sizes = sizing.tranche_sizes(self.cfg, self.inv.cash)
        for i in range(self.cfg.n_levels):
            buy_price = levels.buy_levels[i] * (1.0 - hs_frac)
            sell_price = levels.sell_levels[i] * (1.0 + hs_frac)
            self.book.place(
                Order(Side.BUY, i, buy_price, sizes[i]), ts
            )
            self.book.place(
                Order(Side.SELL, i, sell_price, sizes[i]), ts
            )
        self.grid_centre = centre_r

    def _fill_order(self, order: Order, fill_price: float, ts, available_btc: float) -> dict | None:
        """Execute one fill subject to cash (buys) / inventory (sells). Returns a trade row."""
        cfg = self.cfg
        fee_rate = self._fill_fee_rate()
        holding_mins: float | None = None
        rt_pnl: float | None = None
        if order.side is Side.BUY:
            notional = min(order.size_usd, self.inv.cash / (1.0 + fee_rate))
            if notional < _EPS:
                return None
            qty = notional / fill_price
            fee = self.inv.buy(qty, fill_price, ts, fee_rate)
        else:  # SELL -- long-only, cap at what's available this bar
            qty = min(order.size_usd / fill_price, available_btc)
            if qty < _EPS:
                return None
            n_before = self.inv.n_round_trips
            fee = self.inv.sell(qty, fill_price, ts, fee_rate)
            # True FIFO holding time / realised PnL for the round-trips this sell closed.
            closed = self.inv.round_trips[n_before:]
            if closed:
                tot_qty = sum(rt.qty for rt in closed)
                holding_mins = sum(rt.holding_secs * rt.qty for rt in closed) / tot_qty / 60.0
                rt_pnl = sum(rt.pnl for rt in closed)
        self.book.mark_filled(order, fill_price, ts)
        return {
            "ts": ts,
            "side": order.side.value,
            "level_index": order.level_index,
            "price": fill_price,
            "qty": qty,
            "fee": fee,
            "holding_mins": holding_mins,
            "round_trip_pnl": rt_pnl,
        }

    # ------------------------------------------------------------------ main loop
    def run(self, df: pl.DataFrame, sigma: pl.Series) -> EngineResult:
        """Run the full backtest over an OHLCV frame.

        ``df`` must have columns: timestamp (Datetime), open, high, low, close.
        ``sigma`` is the aligned annualised vol series from ``core.vol``.
        """
        cfg = self.cfg
        ts0 = df["timestamp"][0]

        # Optional inventory seeding (default 0.0 == start flat).
        if cfg.seed_inventory_frac > 0:
            p0 = float(df["close"][0])
            seed_cash = cfg.total_cash * cfg.seed_inventory_frac
            self.inv.buy(seed_cash / p0, p0, ts0, cfg.fee_rate)

        state_rows: list[dict] = []
        trade_rows: list[dict] = []

        ts_col = df["timestamp"]
        high_col = df["high"]
        low_col = df["low"]
        close_col = df["close"]

        for i in range(df.height):
            ts = ts_col[i]
            mid = float(close_col[i])
            sig = sigma[i]
            elapsed = (ts - ts0).total_seconds() / 60.0
            t_rem = self._t_remaining(elapsed)

            # (1-2) vol filter: null (warming up) or below floor -> stand down.
            quoting = sig is not None and sig >= cfg.vol_floor
            if not quoting:
                self.book.cancel_all()
                self.grid_centre = None
            else:
                sig_f = float(sig)
                # (3) reservation price
                r = avellaneda.reservation_price(mid, self.inv.btc, cfg.gamma, sig_f, t_rem)
                hs = avellaneda.half_spread(cfg.gamma, sig_f, t_rem, cfg.kappa)
                # (4) rebalance / (re)place grid
                if self.grid_centre is None or should_rebalance(
                    mid, self.grid_centre, cfg.rebalance_threshold
                ):
                    self.book.cancel_all()
                    self._place_grid(r, hs, ts)

                # (5-6) conservative cross fills against this candle.
                # touch:       fill when the candle range reaches the limit (taker fee + slippage).
                # pessimistic: candle must trade *through* the limit by fill_through_bps before
                #              it fills; fills land at the limit (maker, no slippage).
                bar_high = float(high_col[i])
                bar_low = float(low_col[i])
                pessimistic = cfg.fill_model == "pessimistic"
                through = cfg.fill_through_bps / 1e4 if pessimistic else 0.0
                available_btc = self.inv.btc
                # Process buys (price fell through level) then sells (rose through level).
                for order in sorted(
                    self.book.pending(), key=lambda o: (o.side.value, o.price)
                ):
                    if order.status is not OrderStatus.PENDING:
                        continue
                    if order.side is Side.BUY and bar_low < order.price * (1.0 - through):
                        # LIVE HOOK: real fills come from exchange poll, not candle crossing.
                        fp = order.price if pessimistic else order.price * (1.0 + cfg.slippage_bps / 1e4)
                        row = self._fill_order(order, fp, ts, available_btc)
                        if row:
                            trade_rows.append(row)
                    elif order.side is Side.SELL and bar_high > order.price * (1.0 + through):
                        # LIVE HOOK: real fills come from exchange poll, not candle crossing.
                        fp = order.price if pessimistic else order.price * (1.0 - cfg.slippage_bps / 1e4)
                        row = self._fill_order(order, fp, ts, available_btc)
                        if row:
                            trade_rows.append(row)
                            available_btc -= row["qty"]

            # (7) log state
            state_rows.append(
                {
                    "timestamp": ts,
                    "mid": mid,
                    "sigma": float(sig) if sig is not None else None,
                    "reservation": self.grid_centre,
                    "cash": self.inv.cash,
                    "btc": self.inv.btc,
                    "realised_pnl": self.inv.realised_pnl,
                    "unrealised_pnl": self.inv.mark_to_market(mid),
                    "equity": self.inv.equity(mid),
                    "fees_paid": self.inv.fees_paid,
                    "quoting": quoting,
                }
            )

        return EngineResult(
            state_rows=state_rows,
            trade_rows=trade_rows,
            fill_rate=self.book.fill_rate,
            n_placed=self.book.n_placed,
            n_filled=self.book.n_filled,
        )
