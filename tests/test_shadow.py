"""ShadowGate: Phase 2 gate-only measurement, no orders."""

from __future__ import annotations

from conftest import NOW, make_stale_history

from dpbot.evlog import EvLogger
from dpbot.gate import GateConfig
from dpbot.models import DangerSignal, Quote
from dpbot.shadow import ShadowGate

TICKER = "KXWC26-CRO"


def sig(signal_id: str, score: float, ts: float = NOW) -> DangerSignal:
    return DangerSignal(signal_id=signal_id, ts=ts, video_ts=100.0,
                        danger_score=score, attacking_team="CRO", ticker=TICKER)


def make_shadow(history=None, gate_cfg=None):
    history = history if history is not None else make_stale_history()
    evlog = EvLogger()
    shadow = ShadowGate(gate_cfg or GateConfig(), {TICKER: history}, evlog,
                        entry_threshold=0.55)
    return shadow, evlog, history


def test_stale_market_allows_and_counts_opportunity():
    shadow, evlog, _ = make_shadow()
    verdict = shadow.on_signal(sig("s1", 0.7), NOW)
    assert verdict is not None and verdict.allowed
    summary = shadow.summary()
    assert summary["signals"] == 1
    assert summary["signals_with_stale_entry"] == 1
    assert summary["opportunity_rate"] == 1.0
    assert evlog.records[0]["event"] == "shadow"
    assert evlog.records[0]["allowed"] is True
    assert evlog.records[0]["first_eval"] is True


def test_reacted_market_skips_with_reasons():
    history = make_stale_history()
    # Goal-sized move: mid jumps 8¢ just before the signal.
    history.record_quote(Quote(ts=NOW - 1, bid=48, ask=50))
    shadow, evlog, _ = make_shadow(history)
    verdict = shadow.on_signal(sig("s1", 0.7), NOW)
    assert verdict is not None and not verdict.allowed
    assert "jump" in verdict.reasons
    assert shadow.summary()["opportunity_rate"] == 0.0
    assert shadow.summary()["skip_reasons"]["jump"] == 1


def test_below_threshold_and_unknown_ticker_ignored():
    shadow, evlog, _ = make_shadow()
    assert shadow.on_signal(sig("s1", 0.3), NOW) is None      # sub-threshold
    other = DangerSignal(signal_id="s2", ts=NOW, video_ts=0.0, danger_score=0.9,
                         attacking_team="POR", ticker="UNKNOWN")
    assert shadow.on_signal(other, NOW) is None               # no history
    assert shadow.summary()["signals"] == 0
    assert evlog.records == []


def test_signal_allowed_once_counts_even_if_later_evals_skip():
    history = make_stale_history()
    shadow, _, _ = make_shadow(history)
    assert shadow.on_signal(sig("s1", 0.7), NOW).allowed
    # Market reacts mid-possession; later evals of the same signal skip.
    history.record_quote(Quote(ts=NOW + 1, bid=48, ask=50))
    assert not shadow.on_signal(sig("s1", 0.8, ts=NOW + 2), NOW + 2).allowed
    summary = shadow.summary()
    assert summary["signals"] == 1
    assert summary["signals_with_stale_entry"] == 1
    assert summary["gate_evals"] == 2 and summary["allowed_evals"] == 1
