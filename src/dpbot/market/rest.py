"""Kalshi REST client (plan §7).

- Prod ``https://api.kalshi.com``; always develop against
  ``https://demo-api.kalshi.co`` first.
- Writes (order create/cancel) go through a token bucket sized for the
  Basic tier (~10 writes/s); the bursty idle→fire profile of this strategy
  fits comfortably.
- 429/5xx retried with exponential backoff + jitter.
"""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric import rsa

from dpbot.market.auth import auth_headers

PROD_BASE = "https://api.kalshi.com"
DEMO_BASE = "https://demo-api.kalshi.co"
API_PREFIX = "/trade-api/v2"


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: int) -> None:
        self.rate = rate_per_s
        self.capacity = capacity
        self.tokens = float(capacity)
        self.updated = time.monotonic()

    async def acquire(self) -> None:
        while True:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return
            await asyncio.sleep((1 - self.tokens) / self.rate)


class KalshiREST:
    def __init__(
        self,
        base_url: str = DEMO_BASE,
        key_id: str | None = None,
        private_key: rsa.RSAPrivateKey | None = None,
        writes_per_s: float = 8.0,
        max_retries: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.key_id = key_id
        self.private_key = private_key
        self.max_retries = max_retries
        self._writes = TokenBucket(writes_per_s, capacity=int(writes_per_s))
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=10.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, method: str, path: str) -> dict[str, str]:
        if self.key_id is None or self.private_key is None:
            return {}
        return auth_headers(self.private_key, self.key_id, method, path)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_path = API_PREFIX + path
        for attempt in range(self.max_retries + 1):
            resp = await self._client.request(
                method, full_path, params=params, json=json,
                headers=self._headers(method, full_path),
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt == self.max_retries:
                    resp.raise_for_status()
                await asyncio.sleep(min(30.0, 0.5 * 2**attempt) + random.uniform(0, 0.25))
                continue
            resp.raise_for_status()
            return resp.json() if resp.content else {}
        raise RuntimeError("unreachable")

    # -- public market data -------------------------------------------------

    async def get_markets(self, **params: Any) -> dict[str, Any]:
        return await self._request("GET", "/markets", params=params)

    async def get_market(self, ticker: str) -> dict[str, Any]:
        return await self._request("GET", f"/markets/{ticker}")

    async def get_orderbook(self, ticker: str, depth: int = 10) -> dict[str, Any]:
        return await self._request("GET", f"/markets/{ticker}/orderbook", params={"depth": depth})

    # -- portfolio (auth required) --------------------------------------------

    async def get_balance(self) -> dict[str, Any]:
        return await self._request("GET", "/portfolio/balance")

    async def get_positions(self, **params: Any) -> dict[str, Any]:
        return await self._request("GET", "/portfolio/positions", params=params)

    async def get_fills(self, **params: Any) -> dict[str, Any]:
        return await self._request("GET", "/portfolio/fills", params=params)

    async def create_order(
        self,
        ticker: str,
        *,
        action: str,
        side: str,
        count: int,
        yes_price: int | None = None,
        no_price: int | None = None,
        order_type: str = "limit",
        time_in_force: str | None = None,
        client_order_id: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        await self._writes.acquire()
        body: dict[str, Any] = {
            "ticker": ticker,
            "action": action,
            "side": side,
            "count": count,
            "type": order_type,
            "client_order_id": client_order_id or str(uuid.uuid4()),
            **extra,
        }
        if yes_price is not None:
            body["yes_price"] = yes_price
        if no_price is not None:
            body["no_price"] = no_price
        if time_in_force is not None:
            body["time_in_force"] = time_in_force
        return await self._request("POST", "/portfolio/orders", json=body)

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        await self._writes.acquire()
        return await self._request("DELETE", f"/portfolio/orders/{order_id}")
