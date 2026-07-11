"""Broker interface used by the engine — identical for paper and live so the
Phase 3 → Phase 4 switch is one constructor swap.

All prices are YES-side integer cents. ``now`` is passed in rather than
read from the wall clock so replays are deterministic; the live broker may
ignore it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from dpbot.models import Fill, Order

FillListener = Callable[[Order, Fill], None]


class Broker(ABC):
    def __init__(self) -> None:
        self._fill_listener: FillListener | None = None

    def set_fill_listener(self, listener: FillListener) -> None:
        """Called for fills on *resting* orders (the latency-immune TP leg)."""
        self._fill_listener = listener

    def _notify_fill(self, order: Order, fill: Fill) -> None:
        if self._fill_listener:
            self._fill_listener(order, fill)

    @abstractmethod
    async def buy_ioc(self, ticker: str, limit_price: int, count: int, now: float) -> Order:
        """Entry leg: immediate-or-cancel YES buy up to ``limit_price``."""

    @abstractmethod
    async def sell_ioc(self, ticker: str, limit_price: int, count: int, now: float) -> Order:
        """Fizzle leg: immediate-or-cancel YES sell down to ``limit_price``."""

    @abstractmethod
    async def place_resting_sell(self, ticker: str, price: int, count: int, now: float) -> Order:
        """The resting take-profit at X + TARGET_JUMP (plan §0 step 4)."""

    @abstractmethod
    async def cancel(self, order_id: str, now: float) -> Order:
        """Cancel a resting order; returns its final state. If the order
        filled before the cancel landed (goal-spike race), the returned
        order is FILLED and the caller must treat it as a TP fill."""
