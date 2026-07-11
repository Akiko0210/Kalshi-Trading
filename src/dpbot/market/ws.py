"""Kalshi WebSocket v2 listener (plan §7): orderbook + ticker + trade (+ fill).

Auto-reconnects with backoff+jitter, resubscribes, and detects per-sid
sequence gaps (a gap forces a reconnect so the book is re-snapshotted).
``route_message`` folds messages into the Orderbook/MarketHistory that the
gate reads.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any, AsyncIterator, Callable

import websockets
from cryptography.hazmat.primitives.asymmetric import rsa

from dpbot.market.auth import auth_headers
from dpbot.market.book import Orderbook
from dpbot.market.history import MarketHistory
from dpbot.models import Quote, TradePrint

PROD_WS_URL = "wss://api.kalshi.com/trade-api/ws/v2"
DEMO_WS_URL = "wss://demo-api.kalshi.co/trade-api/ws/v2"
WS_AUTH_PATH = "/trade-api/ws/v2"


class KalshiWS:
    def __init__(
        self,
        url: str,
        key_id: str,
        private_key: rsa.RSAPrivateKey,
        tickers: list[str],
        channels: tuple[str, ...] = ("orderbook_delta", "ticker", "trade"),
    ) -> None:
        self.url = url
        self.key_id = key_id
        self.private_key = private_key
        self.tickers = tickers
        self.channels = channels
        self._cmd_id = 0

    def _auth(self) -> dict[str, str]:
        return auth_headers(self.private_key, self.key_id, "GET", WS_AUTH_PATH)

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        """Yield parsed messages forever; reconnect on any failure."""
        attempt = 0
        while True:
            try:
                async with websockets.connect(
                    self.url, additional_headers=self._auth(), ping_interval=10
                ) as ws:
                    attempt = 0
                    await self._subscribe(ws)
                    last_seq: dict[int, int] = {}
                    async for raw in ws:
                        msg = json.loads(raw)
                        sid, seq = msg.get("sid"), msg.get("seq")
                        if sid is not None and seq is not None:
                            expected = last_seq.get(sid)
                            if expected is not None and seq != expected + 1:
                                raise ConnectionError(f"seq gap on sid {sid}: {expected} -> {seq}")
                            last_seq[sid] = seq
                        yield msg
            except asyncio.CancelledError:
                raise
            except Exception:
                delay = min(30.0, 0.5 * 2**attempt) + random.uniform(0, 0.5)
                attempt += 1
                await asyncio.sleep(delay)

    async def _subscribe(self, ws: Any) -> None:
        self._cmd_id += 1
        await ws.send(json.dumps({
            "id": self._cmd_id,
            "cmd": "subscribe",
            "params": {"channels": list(self.channels), "market_tickers": self.tickers},
        }))


def route_message(
    msg: dict[str, Any],
    books: dict[str, Orderbook],
    histories: dict[str, MarketHistory],
    now: float | None = None,
    on_trade: Callable[[str, TradePrint], None] | None = None,
) -> str | None:
    """Fold one WS message into book/history state; returns the ticker touched."""
    ts = now if now is not None else time.time()
    mtype = msg.get("type")
    body = msg.get("msg", {})
    ticker = body.get("market_ticker")
    if ticker is None:
        return None

    book = books.get(ticker)
    history = histories.get(ticker)

    if mtype == "orderbook_snapshot" and book is not None:
        book.apply_snapshot(body.get("yes"), body.get("no"))
    elif mtype == "orderbook_delta" and book is not None:
        book.apply_delta(body["side"], int(body["price"]), int(body["delta"]))
    elif mtype == "ticker" and history is not None:
        bid, ask = body.get("yes_bid"), body.get("yes_ask")
        if bid is not None and ask is not None:
            history.record_quote(Quote(ts=ts, bid=int(bid), ask=int(ask)))
        return ticker
    elif mtype == "trade" and history is not None:
        trade = TradePrint(
            ts=float(body.get("ts", ts)),
            price=int(body["yes_price"]),
            count=int(body["count"]),
            taker_side=body.get("taker_side", "yes"),
        )
        history.record_trade(trade)
        if on_trade:
            on_trade(ticker, trade)
        return ticker

    # Keep history quotes flowing from book updates too (finer-grained than ticker).
    if mtype in ("orderbook_snapshot", "orderbook_delta") and book is not None and history is not None:
        history.record_quote(book.quote(ts))
    return ticker
