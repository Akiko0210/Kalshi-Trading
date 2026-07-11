"""Risk caps, kill switch, and danger-score-proportional sizing (plan §4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskConfig:
    max_contracts_per_trade: int = 20
    min_contracts_per_trade: int = 1
    size_score_floor: float = 0.55      # score at which sizing starts (entry threshold)
    max_open_positions: int = 1
    max_daily_loss_cents: int = 5_000   # $50 hard stop (plan Phase 4)
    max_trades_per_day: int = 30


class RiskManager:
    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg
        self.realized_pnl_cents = 0
        self.trades_today = 0
        self.open_positions = 0
        self.killed = False
        self.kill_reason: str | None = None

    def trip_kill_switch(self, reason: str) -> None:
        self.killed = True
        self.kill_reason = reason

    def can_enter(self) -> tuple[bool, str | None]:
        if self.killed:
            return False, f"kill_switch:{self.kill_reason}"
        if self.open_positions >= self.cfg.max_open_positions:
            return False, "max_open_positions"
        if self.trades_today >= self.cfg.max_trades_per_day:
            return False, "max_trades_per_day"
        if -self.realized_pnl_cents >= self.cfg.max_daily_loss_cents:
            return False, "daily_loss_cap"
        return True, None

    def size_for(self, danger_score: float) -> int:
        """Linear ramp from min contracts at the score floor to max at 1.0."""
        floor = self.cfg.size_score_floor
        if danger_score < floor:
            return 0
        span = 1.0 - floor
        frac = (danger_score - floor) / span if span > 0 else 1.0
        lo, hi = self.cfg.min_contracts_per_trade, self.cfg.max_contracts_per_trade
        return max(lo, min(hi, round(lo + frac * (hi - lo))))

    def on_entry(self) -> None:
        self.open_positions += 1
        self.trades_today += 1

    def on_exit(self, pnl_cents: int) -> None:
        self.open_positions = max(0, self.open_positions - 1)
        self.realized_pnl_cents += pnl_cents
        if -self.realized_pnl_cents >= self.cfg.max_daily_loss_cents:
            self.trip_kill_switch("daily_loss_cap")
