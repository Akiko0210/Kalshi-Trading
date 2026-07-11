"""Shared fixtures: a stale, thin market like the one the strategy hunts."""

from __future__ import annotations

import pytest

from dpbot.market.book import Orderbook
from dpbot.market.history import MarketHistory
from dpbot.models import Quote, TradePrint

NOW = 1_750_000_000.0


def make_stale_history(
    now: float = NOW,
    duration_s: float = 400.0,
    bid: int = 40,
    ask: int = 42,
    trade_every_s: float = 10.0,
    trade_count: int = 2,
) -> MarketHistory:
    """Quotes every second and a small trade trickle — a quiet human market."""
    history = MarketHistory()
    t = now - duration_s
    next_trade = t
    while t <= now:
        history.record_quote(Quote(ts=t, bid=bid, ask=ask))
        if t >= next_trade:
            history.record_trade(TradePrint(ts=t, price=bid + 1, count=trade_count,
                                            taker_side="yes"))
            next_trade += trade_every_s
        t += 1.0
    return history


def make_book(ticker: str = "T", bid: int = 40, ask: int = 42,
              bid_size: int = 50, ask_size: int = 50) -> Orderbook:
    book = Orderbook(ticker)
    book.apply_snapshot(yes=[[bid, bid_size]], no=[[100 - ask, ask_size]])
    return book


@pytest.fixture
def stale_history() -> MarketHistory:
    return make_stale_history()


@pytest.fixture
def book() -> Orderbook:
    return make_book()
