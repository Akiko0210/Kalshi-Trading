"""Decision/sync layer (plan §4): DETECT → GATE → ENTER → resting TP → fizzle.

State machine per market:

    IDLE ──signal ≥ entry_threshold, gate OK──▶ HOLDING (TP resting at X+jump)
    HOLDING ──TP fills (goal spike)──▶ IDLE            (win, latency-immune)
    HOLDING ──score decays / timeout──▶ FIZZLING ──flat──▶ IDLE   (small loss)
    any ──kill switch──▶ HALTED

Entry is the only latency-exposed leg and is guarded by the gate plus
chase protection; the profit leg is a resting order (plan §3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from dpbot.evlog import EvLogger
from dpbot.execution.broker import Broker
from dpbot.fees import FeeModel
from dpbot.gate import GateConfig, evaluate_gate
from dpbot.market.book import Orderbook
from dpbot.market.history import MarketHistory
from dpbot.models import DangerSignal, Fill, Order, OrderStatus
from dpbot.risk import RiskManager


@dataclass(frozen=True)
class StrategyConfig:
    target_jump_cents: int = 6      # TARGET_JUMP, absolute pp (plan §1a)
    price_ceiling_cents: int = 98   # only enter when X + jump ≤ ceiling
    entry_threshold: float = 0.55   # calibrated danger_score to trigger entry
    exit_threshold: float = 0.35    # fizzle when score decays below this…
    fizzle_grace_s: float = 4.0     # …for this long
    signal_silence_s: float = 6.0   # or when the signal stops updating
    max_hold_s: float = 45.0        # hard timeout on any position
    min_edge_margin_cents: int = 1  # jump must clear fees+spread by this (§1a floor)
    fizzle_max_slip_cents: int = 3  # cut-loss limit: bid minus this


class EngineState(Enum):
    IDLE = "idle"
    HOLDING = "holding"
    FIZZLING = "fizzling"
    HALTED = "halted"


@dataclass
class _Position:
    signal: DangerSignal
    entry_order: Order
    tp_order: Order
    opened_ts: float
    spread_at_entry: int | None
    last_score: float
    last_signal_ts: float
    below_since: float | None = None
    exited_count: int = 0
    exited_value: int = 0
    tp_filled_count: int = 0
    fees_cents: int = 0
    halted: bool = False


class Engine:
    def __init__(
        self,
        ticker: str,
        cfg: StrategyConfig,
        gate_cfg: GateConfig,
        history: MarketHistory,
        book: Orderbook,
        broker: Broker,
        risk: RiskManager,
        evlog: EvLogger,
        fees: FeeModel | None = None,
    ) -> None:
        self.ticker = ticker
        self.cfg = cfg
        self.gate_cfg = gate_cfg
        self.history = history
        self.book = book
        self.broker = broker
        self.risk = risk
        self.evlog = evlog
        self.fees = fees or FeeModel()
        self.state = EngineState.IDLE
        self.position: _Position | None = None
        broker.set_fill_listener(self.on_fill)

    # -- signal path --------------------------------------------------------

    async def on_signal(self, sig: DangerSignal, now: float) -> None:
        if sig.ticker != self.ticker:
            return
        if self.position is not None:
            if sig.signal_id == self.position.signal.signal_id:
                self._track_score(sig, now)
            elif sig.danger_score >= self.cfg.entry_threshold:
                self._log_skip(sig, now, ("position_open",), {})
            return
        if self.state is EngineState.HALTED:
            self._log_skip(sig, now, ("halted",), {})
            return
        if sig.danger_score < self.cfg.entry_threshold:
            return  # sub-threshold chatter; not a decision, don't log
        await self._try_enter(sig, now)

    async def _try_enter(self, sig: DangerSignal, now: float) -> None:
        ok, reason = self.risk.can_enter()
        if not ok:
            self._log_skip(sig, now, (reason,), {})
            return

        verdict = evaluate_gate(self.history, now, self.gate_cfg)
        if not verdict.allowed:
            self._log_skip(sig, now, verdict.reasons, verdict.metrics)
            return

        quote = self.book.quote(now)
        ask = quote.ask
        if ask is None:
            self._log_skip(sig, now, ("no_ask",), verdict.metrics)
            return

        # Chase protection (§1): if mid moved since the signal, we're late.
        mid_at_signal = self.history.mid_at(sig.ts)
        if quote.mid is not None and mid_at_signal is not None:
            if abs(quote.mid - mid_at_signal) > self.gate_cfg.max_chase_cents:
                self._log_skip(sig, now, ("chase",), verdict.metrics)
                return

        # Ceiling clamp (§1a): no room for the jump ⇒ not a trade.
        tp_target = ask + self.cfg.target_jump_cents
        if tp_target > self.cfg.price_ceiling_cents:
            self._log_skip(sig, now, ("ceiling",), verdict.metrics)
            return

        # Fee/spread floor (§1a): jump must clear round-trip costs. The TP
        # exit is a maker leg (free on most markets); set
        # fees.maker_fee_cents_per_contract = 2 to recover the plan's
        # literal 2×taker floor.
        spread = quote.spread or 0
        fee_rt = self.fees.taker(ask, 1) + self.fees.maker(min(tp_target, 99), 1)
        if self.cfg.target_jump_cents < fee_rt + spread + self.cfg.min_edge_margin_cents:
            self._log_skip(sig, now, ("fee_floor",), verdict.metrics)
            return

        count = self.risk.size_for(sig.danger_score)
        if count <= 0:
            self._log_skip(sig, now, ("size_zero",), verdict.metrics)
            return

        entry = await self.broker.buy_ioc(self.ticker, ask, count, now)
        if entry.filled_count == 0:
            self._log_skip(sig, now, ("no_fill",), verdict.metrics)
            return

        # Resting TP the instant we're filled (plan §0 step 4): X + jump,
        # clamped at 99¢.
        x = math.ceil(entry.avg_fill_price - 1e-9)
        tp_price = min(99, x + self.cfg.target_jump_cents)
        tp = await self.broker.place_resting_sell(self.ticker, tp_price, entry.filled_count, now)

        entry_fees = sum(self.fees.taker(f.price, f.count) for f in entry.fills)
        self.position = _Position(
            signal=sig, entry_order=entry, tp_order=tp, opened_ts=now,
            spread_at_entry=quote.spread, last_score=sig.danger_score,
            last_signal_ts=now, fees_cents=entry_fees,
        )
        self.state = EngineState.HOLDING
        self.risk.on_entry()
        self.evlog.log({
            "event": "entry", "ts": now, "ticker": self.ticker,
            "signal_id": sig.signal_id, "danger_score": sig.danger_score,
            "p_offside": sig.p_offside, "entry_price": entry.avg_fill_price,
            "count": entry.filled_count, "requested_count": count,
            "tp_price": tp_price, "spread_at_entry": quote.spread,
            "gate": verdict.metrics,
        })

    def _track_score(self, sig: DangerSignal, now: float) -> None:
        pos = self.position
        assert pos is not None
        pos.last_score = sig.danger_score
        pos.last_signal_ts = now
        if sig.danger_score < self.cfg.exit_threshold:
            if pos.below_since is None:
                pos.below_since = now
        else:
            pos.below_since = None

    # -- timers / fizzle ------------------------------------------------------

    async def on_time(self, now: float) -> None:
        pos = self.position
        if pos is None:
            return
        if self.state is EngineState.HOLDING and self._should_fizzle(pos, now):
            await self._begin_fizzle(now)
        if self.state is EngineState.FIZZLING:
            await self._work_exit(now)

    def _should_fizzle(self, pos: _Position, now: float) -> bool:
        if now - pos.opened_ts >= self.cfg.max_hold_s:
            return True
        if pos.below_since is not None and now - pos.below_since >= self.cfg.fizzle_grace_s:
            return True
        if now - pos.last_signal_ts >= self.cfg.signal_silence_s:
            return True   # perception stopped talking about this possession
        return False

    async def _begin_fizzle(self, now: float) -> None:
        pos = self.position
        assert pos is not None
        final = await self.broker.cancel(pos.tp_order.order_id, now)
        # Goal-spike race: if the TP filled before the cancel landed, the
        # fills already arrived via on_fill and the position may be flat.
        if final.status is OrderStatus.FILLED or self.position is None:
            return
        self.state = EngineState.FIZZLING
        await self._work_exit(now)

    async def _work_exit(self, now: float) -> None:
        pos = self.position
        if pos is None:
            return
        remaining = pos.entry_order.filled_count - pos.exited_count
        if remaining <= 0:
            self._finalize(now)
            return
        bid = self.book.best_yes_bid
        if bid is None:
            return  # no liquidity at all; retry on next tick
        limit = max(1, bid - self.cfg.fizzle_max_slip_cents)
        order = await self.broker.sell_ioc(self.ticker, limit, remaining, now)
        for f in order.fills:
            pos.exited_count += f.count
            pos.exited_value += f.price * f.count
            pos.fees_cents += self.fees.taker(f.price, f.count)
        if pos.exited_count >= pos.entry_order.filled_count:
            self._finalize(now)

    # -- fills (broker callback, includes the latency-immune TP leg) ---------

    def on_fill(self, order: Order, fill: Fill) -> None:
        pos = self.position
        if pos is None or order.order_id != pos.tp_order.order_id:
            return
        pos.exited_count += fill.count
        pos.exited_value += fill.price * fill.count
        pos.tp_filled_count += fill.count
        pos.fees_cents += self.fees.maker(fill.price, fill.count)
        if pos.exited_count >= pos.entry_order.filled_count:
            self._finalize(fill.ts)

    # -- kill switch ----------------------------------------------------------

    async def halt(self, now: float, reason: str) -> None:
        self.risk.trip_kill_switch(reason)
        pos = self.position
        if pos is not None:
            pos.halted = True
            if self.state is EngineState.HOLDING:
                await self._begin_fizzle(now)
            if self.state is EngineState.FIZZLING:
                await self._work_exit(now)
        if self.position is None:
            self.state = EngineState.HALTED

    # -- bookkeeping ------------------------------------------------------------

    def _finalize(self, now: float) -> None:
        pos = self.position
        assert pos is not None
        pnl = pos.exited_value - pos.entry_order.fill_value - pos.fees_cents
        if pos.halted:
            outcome = "halt"
        elif pos.tp_filled_count >= pos.entry_order.filled_count:
            outcome = "tp_fill"
        elif pos.tp_filled_count > 0:
            outcome = "partial_tp"   # thin-book exit liquidity showing (§9.2)
        else:
            outcome = "fizzle"
        self.evlog.log({
            "event": "exit", "ts": now, "ticker": self.ticker,
            "signal_id": pos.signal.signal_id, "outcome": outcome,
            "entry_price": pos.entry_order.avg_fill_price,
            "exit_price": pos.exited_value / pos.exited_count if pos.exited_count else None,
            "count": pos.entry_order.filled_count,
            "tp_filled_count": pos.tp_filled_count,
            "tp_price": pos.tp_order.price,
            "pnl_cents": pnl, "fees_cents": pos.fees_cents,
            "hold_s": now - pos.opened_ts,
            "spread_at_entry": pos.spread_at_entry,
        })
        self.risk.on_exit(pnl)
        self.position = None
        self.state = EngineState.HALTED if (pos.halted or self.risk.killed) else EngineState.IDLE

    def _log_skip(self, sig: DangerSignal, now: float, reasons: tuple, metrics: dict) -> None:
        self.evlog.log({
            "event": "skip", "ts": now, "ticker": self.ticker,
            "signal_id": sig.signal_id, "danger_score": sig.danger_score,
            "reasons": list(reasons), "gate": metrics,
        })
