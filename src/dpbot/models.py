"""Core domain types shared across the bot.

Conventions:
- Prices are integer cents. A Kalshi contract price of 40¢ ≈ 40% implied
  win probability, which is why TARGET_JUMP is added absolutely (plan §1a).
- Timestamps are float unix seconds unless a field name says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

Side = Literal["yes", "no"]
Action = Literal["buy", "sell"]


@dataclass(frozen=True)
class Quote:
    """Top-of-book snapshot, quoted from the YES side."""

    ts: float
    bid: int | None
    ask: int | None

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2

    @property
    def spread(self) -> int | None:
        if self.bid is None or self.ask is None:
            return None
        return self.ask - self.bid


@dataclass(frozen=True)
class TradePrint:
    """A public trade, quoted from the YES side."""

    ts: float
    price: int
    count: int
    taker_side: Side


@dataclass(frozen=True)
class DangerSignal:
    """Output of the perception pipeline for one dangerous possession.

    ``danger_score`` must be calibrated (plan §2): 0.7 should empirically
    mean ~70% of such moments produce a goal within the horizon.
    A possession keeps its ``signal_id`` across frames; the score is
    re-emitted as it evolves so the engine can detect the fizzle.
    """

    signal_id: str
    ts: float                 # wall clock when produced (already ~video_lag late)
    video_ts: float           # position on the video clock, seconds
    danger_score: float
    attacking_team: str       # e.g. "CRO"
    ticker: str               # market this signal trades, e.g. "KXWC26-CRO"
    p_offside: float | None = None
    offside_confidence: float = 0.0


class OrderStatus(str, Enum):
    PENDING = "pending"
    RESTING = "resting"
    FILLED = "filled"
    CANCELED = "canceled"
    EXPIRED = "expired"     # IOC remainder that did not fill


@dataclass
class Order:
    order_id: str
    ticker: str
    side: Side
    action: Action
    price: int              # limit price in cents
    count: int
    tif: Literal["ioc", "gtc"]
    status: OrderStatus = OrderStatus.PENDING
    filled_count: int = 0
    fill_value: int = 0     # sum of price*count over fills, cents
    fills: list["Fill"] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.count - self.filled_count

    @property
    def avg_fill_price(self) -> float | None:
        if self.filled_count == 0:
            return None
        return self.fill_value / self.filled_count

    def record_fill(self, fill: "Fill") -> None:
        self.fills.append(fill)
        self.filled_count += fill.count
        self.fill_value += fill.price * fill.count
        if self.filled_count >= self.count:
            self.status = OrderStatus.FILLED


@dataclass(frozen=True)
class Fill:
    order_id: str
    ts: float
    price: int
    count: int
    is_taker: bool
