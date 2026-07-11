"""Orderbook state built from Kalshi WS snapshots and deltas.

Kalshi books quote resting *bids* on both sides: a resting NO bid at price
p is an offer to sell YES at 100 − p, so the YES ask is derived from the
best NO bid. All quotes here are normalized to the YES side.
"""

from __future__ import annotations

from typing import Iterator

from dpbot.models import Quote


class Orderbook:
    def __init__(self, ticker: str) -> None:
        self.ticker = ticker
        self._yes: dict[int, int] = {}   # yes bid price -> size
        self._no: dict[int, int] = {}    # no bid price -> size

    def apply_snapshot(
        self,
        yes: list[tuple[int, int]] | list[list[int]] | None,
        no: list[tuple[int, int]] | list[list[int]] | None,
    ) -> None:
        self._yes = {int(p): int(s) for p, s in (yes or []) if s > 0}
        self._no = {int(p): int(s) for p, s in (no or []) if s > 0}

    def apply_delta(self, side: str, price: int, delta: int) -> None:
        levels = self._yes if side == "yes" else self._no
        size = levels.get(price, 0) + delta
        if size > 0:
            levels[price] = size
        else:
            levels.pop(price, None)

    @property
    def best_yes_bid(self) -> int | None:
        return max(self._yes) if self._yes else None

    @property
    def best_yes_ask(self) -> int | None:
        return (100 - max(self._no)) if self._no else None

    def quote(self, ts: float) -> Quote:
        return Quote(ts=ts, bid=self.best_yes_bid, ask=self.best_yes_ask)

    def asks(self) -> Iterator[tuple[int, int]]:
        """(yes ask price, size), best (lowest) first — for IOC buy walking."""
        for no_price in sorted(self._no, reverse=True):
            yield 100 - no_price, self._no[no_price]

    def bids(self) -> Iterator[tuple[int, int]]:
        """(yes bid price, size), best (highest) first — for IOC sell walking."""
        for price in sorted(self._yes, reverse=True):
            yield price, self._yes[price]

    def ask_depth_at(self, price: int) -> int:
        """Displayed sell-side size at a YES ask level (our maker queue)."""
        return self._no.get(100 - price, 0)
