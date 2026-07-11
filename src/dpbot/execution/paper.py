"""Paper broker with a thin-market fill model (plan Phase 3).

Fill rules:
- IOC orders walk the displayed book up/down to their limit — partial
  fills happen when displayed depth is thin (self-impact via displayed
  depth only; persistent market impact is a known unmodeled risk, §9.6).
- A resting sell joins the queue *behind* the size already displayed at
  its level. It fills when (a) YES-taker trade prints at or through its
  price consume the queue ahead and then reach it, or (b) the best bid
  crosses its price (someone bid through the offer).

This is exactly the "can the resting TP actually fill at size?" question
(P_fill in the EV equation) — replay real books through it and read the
answer off the EV log.
"""

from __future__ import annotations

import itertools

from dpbot.execution.broker import Broker
from dpbot.market.book import Orderbook
from dpbot.models import Fill, Order, OrderStatus, TradePrint


class _RestingSell:
    def __init__(self, order: Order, queue_ahead: int) -> None:
        self.order = order
        self.queue_ahead = queue_ahead


class PaperBroker(Broker):
    def __init__(self, book: Orderbook) -> None:
        super().__init__()
        self.book = book
        self._resting: dict[str, _RestingSell] = {}
        self._ids = itertools.count(1)

    def _next_id(self) -> str:
        return f"paper-{next(self._ids)}"

    # -- taker legs --------------------------------------------------------

    async def buy_ioc(self, ticker: str, limit_price: int, count: int, now: float) -> Order:
        order = Order(self._next_id(), ticker, "yes", "buy", limit_price, count, "ioc")
        for price, size in self.book.asks():
            if price > limit_price or order.remaining == 0:
                break
            take = min(size, order.remaining)
            order.record_fill(Fill(order.order_id, now, price, take, is_taker=True))
        if order.status is not OrderStatus.FILLED:
            order.status = OrderStatus.EXPIRED
        return order

    async def sell_ioc(self, ticker: str, limit_price: int, count: int, now: float) -> Order:
        order = Order(self._next_id(), ticker, "yes", "sell", limit_price, count, "ioc")
        for price, size in self.book.bids():
            if price < limit_price or order.remaining == 0:
                break
            take = min(size, order.remaining)
            order.record_fill(Fill(order.order_id, now, price, take, is_taker=True))
        if order.status is not OrderStatus.FILLED:
            order.status = OrderStatus.EXPIRED
        return order

    # -- maker leg (the resting TP) -----------------------------------------

    async def place_resting_sell(self, ticker: str, price: int, count: int, now: float) -> Order:
        order = Order(self._next_id(), ticker, "yes", "sell", price, count, "gtc",
                      status=OrderStatus.RESTING)
        self._resting[order.order_id] = _RestingSell(order, self.book.ask_depth_at(price))
        return order

    async def cancel(self, order_id: str, now: float) -> Order:
        resting = self._resting.pop(order_id, None)
        if resting is None:
            raise KeyError(f"unknown order {order_id}")
        if resting.order.status is OrderStatus.RESTING:
            resting.order.status = OrderStatus.CANCELED
        return resting.order

    # -- market-event hooks (call these from the replay / live data loop) ---

    def on_trade(self, trade: TradePrint) -> None:
        """YES-taker prints at/through a resting sell consume its queue then fill it."""
        if trade.taker_side != "yes":
            return
        for resting in list(self._resting.values()):
            order = resting.order
            if order.status is not OrderStatus.RESTING or trade.price < order.price:
                continue
            volume = trade.count
            eaten = min(resting.queue_ahead, volume)
            resting.queue_ahead -= eaten
            volume -= eaten
            if volume <= 0:
                continue
            take = min(volume, order.remaining)
            order.record_fill(Fill(order.order_id, trade.ts, order.price, take, is_taker=False))
            self._notify_fill(order, order.fills[-1])
            if order.status is OrderStatus.FILLED:
                self._resting.pop(order.order_id, None)

    def on_book_update(self, now: float) -> None:
        """A bid crossing a resting sell's price fills it at its limit."""
        bid = self.book.best_yes_bid
        if bid is None:
            return
        for resting in list(self._resting.values()):
            order = resting.order
            if order.status is OrderStatus.RESTING and bid >= order.price:
                take = order.remaining
                order.record_fill(Fill(order.order_id, now, order.price, take, is_taker=False))
                self._notify_fill(order, order.fills[-1])
                self._resting.pop(order.order_id, None)
