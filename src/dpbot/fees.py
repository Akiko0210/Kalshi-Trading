"""Kalshi fee model (plan §7: "Fee ≈ $0.02/contract in every EV check").

Kalshi's published trading fee is ceil($0.07 × C × P × (1 − P)) with P in
dollars, charged to takers; resting (maker) orders are free on most
markets. Near mid prices this is the plan's flat ~2¢/contract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def taker_fee_cents(price: int, count: int) -> int:
    """Fee in cents for ``count`` contracts taken at ``price`` cents."""
    if count <= 0:
        return 0
    return math.ceil(7 * count * price * (100 - price) / 10_000)


@dataclass(frozen=True)
class FeeModel:
    # Resting TP is a maker order; keep the knob so a conservative run can
    # price it as if it paid taker fees too.
    maker_fee_cents_per_contract: int = 0

    def taker(self, price: int, count: int) -> int:
        return taker_fee_cents(price, count)

    def maker(self, price: int, count: int) -> int:
        return self.maker_fee_cents_per_contract * max(count, 0)

    def round_trip_worst_case(self, entry_price: int, exit_price: int, count: int) -> int:
        """Conservative both-legs-taker estimate for the §1a fee floor."""
        return self.taker(entry_price, count) + self.taker(exit_price, count)
