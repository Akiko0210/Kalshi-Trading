"""Live Kalshi broker (plan Phase 4) — same interface as the paper broker.

Orders are placed over REST; fills for resting orders arrive on the WS
``fill`` channel and must be routed in via :meth:`on_ws_fill`. IOC entry
fills are read from the order-create response.

Point this at ``demo-api.kalshi.co`` first (plan §7); production only
after paper ≈ live at tiny size.
"""

from __future__ import annotations

import time
from typing import Any

from dpbot.execution.broker import Broker
from dpbot.market.rest import KalshiREST
from dpbot.models import Fill, Order, OrderStatus


def _order_from_response(resp: dict[str, Any], tif: str) -> Order:
    o = resp.get("order", resp)
    order = Order(
        order_id=o["order_id"],
        ticker=o["ticker"],
        side=o.get("side", "yes"),
        action=o["action"],
        price=int(o.get("yes_price") or 0),
        count=int(o.get("initial_count") or o.get("count") or 0),
        tif=tif,  # type: ignore[arg-type]
    )
    filled = int(o.get("fill_count") or 0)
    if filled:
        avg = int(o.get("yes_price") or order.price)
        order.record_fill(Fill(order.order_id, time.time(), avg, filled, is_taker=True))
    status = o.get("status", "")
    if status == "canceled":
        order.status = OrderStatus.CANCELED
    elif status == "executed" or order.filled_count >= order.count:
        order.status = OrderStatus.FILLED
    elif order.tif == "gtc":
        order.status = OrderStatus.RESTING
    elif order.filled_count < order.count:
        order.status = OrderStatus.EXPIRED
    return order


class KalshiBroker(Broker):
    def __init__(self, rest: KalshiREST) -> None:
        super().__init__()
        self.rest = rest
        self._orders: dict[str, Order] = {}

    async def buy_ioc(self, ticker: str, limit_price: int, count: int, now: float) -> Order:
        resp = await self.rest.create_order(
            ticker, action="buy", side="yes", count=count,
            yes_price=limit_price, time_in_force="ioc",
        )
        order = _order_from_response(resp, "ioc")
        self._orders[order.order_id] = order
        return order

    async def sell_ioc(self, ticker: str, limit_price: int, count: int, now: float) -> Order:
        resp = await self.rest.create_order(
            ticker, action="sell", side="yes", count=count,
            yes_price=limit_price, time_in_force="ioc",
        )
        order = _order_from_response(resp, "ioc")
        self._orders[order.order_id] = order
        return order

    async def place_resting_sell(self, ticker: str, price: int, count: int, now: float) -> Order:
        resp = await self.rest.create_order(
            ticker, action="sell", side="yes", count=count, yes_price=price,
        )
        order = _order_from_response(resp, "gtc")
        self._orders[order.order_id] = order
        return order

    async def cancel(self, order_id: str, now: float) -> Order:
        order = self._orders[order_id]
        try:
            await self.rest.cancel_order(order_id)
            if order.status is OrderStatus.RESTING:
                order.status = OrderStatus.CANCELED
        except Exception:
            # Cancel can race the goal-spike fill; report current known state
            # and let WS fills reconcile (engine handles FILLED).
            pass
        return order

    def on_ws_fill(self, msg: dict[str, Any]) -> None:
        """Route a WS ``fill`` channel message to the engine's listener."""
        body = msg.get("msg", msg)
        order_id = body.get("order_id")
        order = self._orders.get(order_id)
        if order is None:
            return
        fill = Fill(
            order_id=order_id,
            ts=float(body.get("ts", time.time())),
            price=int(body.get("yes_price") or 0),
            count=int(body.get("count") or 0),
            is_taker=bool(body.get("is_taker", False)),
        )
        order.record_fill(fill)
        self._notify_fill(order, fill)
