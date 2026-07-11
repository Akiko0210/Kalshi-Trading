"""Rolling window of quotes and trade prints — the gate's lookback inputs."""

from __future__ import annotations

from collections import deque

from dpbot.models import Quote, TradePrint


class MarketHistory:
    def __init__(self, max_age_s: float = 1800.0) -> None:
        self.max_age_s = max_age_s
        self._quotes: deque[Quote] = deque()
        self._trades: deque[TradePrint] = deque()

    def record_quote(self, quote: Quote) -> None:
        if quote.mid is None:
            return
        self._quotes.append(quote)
        self._evict(quote.ts)

    def record_trade(self, trade: TradePrint) -> None:
        self._trades.append(trade)
        self._evict(trade.ts)

    def _evict(self, now: float) -> None:
        cutoff = now - self.max_age_s
        while self._quotes and self._quotes[0].ts < cutoff:
            self._quotes.popleft()
        while self._trades and self._trades[0].ts < cutoff:
            self._trades.popleft()

    # -- queries ----------------------------------------------------------

    def earliest_ts(self) -> float | None:
        return self._quotes[0].ts if self._quotes else None

    def last_quote(self) -> Quote | None:
        return self._quotes[-1] if self._quotes else None

    def last_mid(self) -> float | None:
        q = self.last_quote()
        return q.mid if q else None

    def mid_at(self, ts: float) -> float | None:
        """Mid as of ``ts``: the latest quote at or before it."""
        result = None
        for q in self._quotes:
            if q.ts > ts:
                break
            result = q.mid
        return result

    def mean_mid(self, t0: float, t1: float) -> float | None:
        mids = [q.mid for q in self._quotes if t0 <= q.ts <= t1 and q.mid is not None]
        if not mids:
            return None
        return sum(mids) / len(mids)

    def volume_between(self, t0: float, t1: float) -> int:
        return sum(t.count for t in self._trades if t0 <= t.ts <= t1)
