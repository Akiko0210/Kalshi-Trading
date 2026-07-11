"""Offline replay (plan Phase 1–3): recorded market + signal events through
the gate/engine/paper-broker loop, producing the EV summary.

This is where gate thresholds get tuned "on recorded market+video pairs
against your measured latency, not by guessing" (§1), and where the
resting-TP fill question (P_fill at size) gets a real number (§9.2).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dpbot.engine import Engine, StrategyConfig
from dpbot.evlog import EvLogger, summarize
from dpbot.execution.paper import PaperBroker
from dpbot.fees import FeeModel
from dpbot.gate import GateConfig
from dpbot.market.book import Orderbook
from dpbot.market.history import MarketHistory
from dpbot.models import DangerSignal, Quote, TradePrint
from dpbot.recording import read_events


@dataclass
class ReplayConfig:
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    fees: FeeModel = field(default_factory=FeeModel)
    # Synthetic displayed depth used when the recording only has top-of-book
    # quotes. Deliberately conservative: thin (plan §9.2). Recordings with
    # book_snapshot/book_delta events use real depth instead.
    default_depth: int = 40


class _MarketRuntime:
    def __init__(self, ticker: str, cfg: ReplayConfig, evlog: EvLogger, risk_factory: Any) -> None:
        self.book = Orderbook(ticker)
        self.history = MarketHistory()
        self.broker = PaperBroker(self.book)
        self.engine = Engine(
            ticker, cfg.strategy, cfg.gate, self.history, self.book,
            self.broker, risk_factory(), evlog, cfg.fees,
        )


async def _replay_async(
    events: list[dict[str, Any]],
    cfg: ReplayConfig,
    evlog: EvLogger,
    risk_factory: Any,
) -> dict[str, _MarketRuntime]:
    markets: dict[str, _MarketRuntime] = {}

    def runtime(ticker: str) -> _MarketRuntime:
        if ticker not in markets:
            markets[ticker] = _MarketRuntime(ticker, cfg, evlog, risk_factory)
        return markets[ticker]

    for ev in events:
        ts = ev["ts"]
        etype = ev["type"] if "type" in ev else ev.get("event")
        if etype == "quote":
            rt = runtime(ev["ticker"])
            bid, ask = ev.get("bid"), ev.get("ask")
            yes = [[int(bid), cfg.default_depth]] if bid is not None else []
            no = [[100 - int(ask), cfg.default_depth]] if ask is not None else []
            rt.book.apply_snapshot(yes, no)
            rt.history.record_quote(Quote(ts=ts, bid=bid, ask=ask))
            rt.broker.on_book_update(ts)
        elif etype == "book_snapshot":
            rt = runtime(ev["ticker"])
            rt.book.apply_snapshot(ev.get("yes"), ev.get("no"))
            rt.history.record_quote(rt.book.quote(ts))
            rt.broker.on_book_update(ts)
        elif etype == "book_delta":
            rt = runtime(ev["ticker"])
            rt.book.apply_delta(ev["side"], int(ev["price"]), int(ev["delta"]))
            rt.history.record_quote(rt.book.quote(ts))
            rt.broker.on_book_update(ts)
        elif etype == "trade":
            rt = runtime(ev["ticker"])
            trade = TradePrint(ts=ts, price=int(ev["price"]), count=int(ev["count"]),
                               taker_side=ev.get("taker_side", "yes"))
            rt.history.record_trade(trade)
            rt.broker.on_trade(trade)
        elif etype == "signal":
            rt = runtime(ev["ticker"])
            sig = DangerSignal(
                signal_id=ev["signal_id"], ts=ts, video_ts=ev.get("video_ts", 0.0),
                danger_score=float(ev["danger_score"]),
                attacking_team=ev.get("attacking_team", ""), ticker=ev["ticker"],
                p_offside=ev.get("p_offside"),
                offside_confidence=ev.get("offside_confidence", 0.0),
            )
            await rt.engine.on_signal(sig, ts)

        for rt in markets.values():
            await rt.engine.on_time(ts)

    return markets


def replay_session(
    events_path: str | Path,
    cfg: ReplayConfig | None = None,
    evlog_path: str | Path | None = None,
    risk_factory: Any = None,
) -> dict[str, Any]:
    """Run a recorded session; returns the aggregated EV summary."""
    from dpbot.risk import RiskConfig, RiskManager

    cfg = cfg or ReplayConfig()
    if risk_factory is None:
        risk_factory = lambda: RiskManager(RiskConfig())
    evlog = EvLogger(evlog_path)
    events = read_events(events_path)
    asyncio.run(_replay_async(events, cfg, evlog, risk_factory))
    evlog.close()
    report = summarize(evlog.records)
    report["events_processed"] = len(events)
    return report
