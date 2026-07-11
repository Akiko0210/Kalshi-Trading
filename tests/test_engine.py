"""Decision engine: the full loop from plan §0 and every skip path from §1/§1a."""

import asyncio
from dataclasses import replace

from dpbot.engine import Engine, EngineState, StrategyConfig
from dpbot.evlog import EvLogger
from dpbot.execution.paper import PaperBroker
from dpbot.gate import GateConfig
from dpbot.models import DangerSignal, Quote, TradePrint
from dpbot.risk import RiskConfig, RiskManager

from conftest import NOW, make_book, make_stale_history


def make_engine(bid=40, ask=42, strategy=None, gate=None, risk_cfg=None, ask_size=50):
    book = make_book(bid=bid, ask=ask, ask_size=ask_size)
    history = make_stale_history(bid=bid, ask=ask)
    broker = PaperBroker(book)
    risk = RiskManager(risk_cfg or RiskConfig())
    evlog = EvLogger()
    engine = Engine("T", strategy or StrategyConfig(), gate or GateConfig(),
                    history, book, broker, risk, evlog)
    return engine, book, broker, risk, evlog


def sig(score=0.8, ts=NOW, signal_id="s1"):
    return DangerSignal(signal_id=signal_id, ts=ts, video_ts=0.0, danger_score=score,
                        attacking_team="CRO", ticker="T")


def test_happy_path_goal_spike_fills_resting_tp():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        assert engine.state is EngineState.HOLDING
        pos = engine.position
        assert pos.entry_order.avg_fill_price == 42
        assert pos.tp_order.price == 48            # X + TARGET_JUMP (§1a)
        assert pos.tp_order.count == 12            # sized from danger_score 0.8
        # goal: market rockets through the resting TP — no reaction needed
        broker.on_trade(TradePrint(ts=NOW + 3, price=55, count=30, taker_side="yes"))
        assert engine.position is None
        assert engine.state is EngineState.IDLE

    asyncio.run(scenario())
    exit_rec = [r for r in evlog.records if r["event"] == "exit"][0]
    assert exit_rec["outcome"] == "tp_fill"
    # 12 * (48-42) = 72 gross, minus 21¢ entry taker fee, maker exit free
    assert exit_rec["pnl_cents"] == 51
    assert risk.realized_pnl_cents == 51
    assert risk.open_positions == 0


def test_fizzle_cancels_tp_and_cuts_at_market():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        # attack dies: same possession id decays below exit threshold
        await engine.on_signal(replace(sig(), danger_score=0.1), NOW + 5)
        await engine.on_time(NOW + 8)              # grace (4s) not yet elapsed
        assert engine.state is EngineState.HOLDING
        await engine.on_time(NOW + 9.5)
        assert engine.state is EngineState.IDLE
        assert engine.position is None

    asyncio.run(scenario())
    exit_rec = [r for r in evlog.records if r["event"] == "exit"][0]
    assert exit_rec["outcome"] == "fizzle"
    # bought 12@42, dumped 12@40, taker fees both legs (21+21)
    assert exit_rec["pnl_cents"] == 12 * (40 - 42) - 42
    assert risk.realized_pnl_cents == exit_rec["pnl_cents"]


def test_signal_silence_triggers_fizzle():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        await engine.on_time(NOW + 6.5)            # perception went quiet > 6s
        assert engine.position is None

    asyncio.run(scenario())
    assert [r["outcome"] for r in evlog.records if r["event"] == "exit"] == ["fizzle"]


def test_max_hold_timeout():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        # keep the score alive; the hard timeout still fires
        for i in range(1, 10):
            await engine.on_signal(replace(sig(), danger_score=0.8), NOW + 5 * i)
            await engine.on_time(NOW + 5 * i)
        assert engine.position is None

    asyncio.run(scenario())
    exit_rec = [r for r in evlog.records if r["event"] == "exit"][0]
    assert exit_rec["hold_s"] >= StrategyConfig().max_hold_s


def test_ceiling_clamp_blocks_high_entries():
    # ask 95: 95 + 6 > 98 — backing a team already at 95¢ is not a trade (§1a)
    engine, *_, evlog = make_engine(bid=93, ask=95)
    asyncio.run(engine.on_signal(sig(), NOW))
    assert engine.position is None
    assert ["ceiling"] == evlog.records[0]["reasons"]


def test_gate_block_is_logged_with_metrics():
    engine, book, broker, risk, evlog = make_engine()
    engine.history.record_quote(Quote(ts=NOW - 5, bid=44, ask=46))  # already moved
    engine.history.record_quote(Quote(ts=NOW - 1, bid=44, ask=46))
    asyncio.run(engine.on_signal(sig(), NOW))
    assert engine.position is None
    rec = evlog.records[0]
    assert rec["event"] == "skip" and "jump" in rec["reasons"]
    assert "jump_cents" in rec["gate"]


def test_chase_protection_aborts_late_entry():
    loose_gate = GateConfig(max_jump_cents=10.0, max_elevation_cents=10.0)
    engine, book, broker, risk, evlog = make_engine(gate=loose_gate)
    # mid moved 41 -> 44 between the signal's timestamp and now
    engine.history.record_quote(Quote(ts=NOW - 1, bid=43, ask=45))
    book.apply_snapshot(yes=[[43, 50]], no=[[55, 50]])
    asyncio.run(engine.on_signal(sig(ts=NOW - 3), NOW))
    assert engine.position is None
    assert ["chase"] == evlog.records[0]["reasons"]


def test_no_ask_skips():
    engine, book, broker, risk, evlog = make_engine()
    book.apply_snapshot(yes=[[40, 50]], no=[])
    asyncio.run(engine.on_signal(sig(), NOW))
    assert ["no_ask"] == evlog.records[0]["reasons"]


def test_partial_entry_fill_sizes_tp_to_fill():
    engine, book, broker, risk, evlog = make_engine(ask_size=5)
    asyncio.run(engine.on_signal(sig(), NOW))
    pos = engine.position
    assert pos.entry_order.filled_count == 5
    assert pos.tp_order.count == 5


def test_partial_tp_then_fizzle_is_flagged():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        broker.on_trade(TradePrint(ts=NOW + 2, price=48, count=5, taker_side="yes"))
        assert engine.position.tp_filled_count == 5
        await engine.on_signal(replace(sig(), danger_score=0.05), NOW + 3)
        await engine.on_time(NOW + 7.5)
        assert engine.position is None

    asyncio.run(scenario())
    exit_rec = [r for r in evlog.records if r["event"] == "exit"][0]
    assert exit_rec["outcome"] == "partial_tp"
    assert exit_rec["tp_filled_count"] == 5


def test_halt_flattens_and_blocks_reentry():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        await engine.halt(NOW + 1, "operator")
        assert engine.position is None
        assert engine.state is EngineState.HALTED
        await engine.on_signal(sig(signal_id="s2", ts=NOW + 2), NOW + 2)

    asyncio.run(scenario())
    exits = [r for r in evlog.records if r["event"] == "exit"]
    assert exits[0]["outcome"] == "halt"
    skips = [r for r in evlog.records if r["event"] == "skip"]
    assert ["halted"] == skips[-1]["reasons"]


def test_daily_loss_cap_halts_engine():
    engine, book, broker, risk, evlog = make_engine(
        risk_cfg=RiskConfig(max_daily_loss_cents=50))

    async def scenario():
        await engine.on_signal(sig(), NOW)
        await engine.on_signal(replace(sig(), danger_score=0.05), NOW + 1)
        await engine.on_time(NOW + 6)              # fizzle: loses 66¢ > 50¢ cap
        assert risk.killed
        assert engine.state is EngineState.HALTED

    asyncio.run(scenario())


def test_second_signal_while_holding_is_skipped():
    engine, book, broker, risk, evlog = make_engine()

    async def scenario():
        await engine.on_signal(sig(), NOW)
        await engine.on_signal(sig(signal_id="other", ts=NOW + 1), NOW + 1)

    asyncio.run(scenario())
    skips = [r for r in evlog.records if r["event"] == "skip"]
    assert ["position_open"] == skips[0]["reasons"]


def test_sub_threshold_signal_does_not_enter_or_log():
    engine, book, broker, risk, evlog = make_engine()
    asyncio.run(engine.on_signal(sig(score=0.3), NOW))
    assert engine.position is None
    assert evlog.records == []
