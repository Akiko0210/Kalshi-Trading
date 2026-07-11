"""The already-priced gate (§1): each blocking condition in isolation."""

from dpbot.gate import GateConfig, evaluate_gate
from dpbot.models import Quote, TradePrint

from conftest import NOW, make_stale_history

CFG = GateConfig()  # W = 8 + 2 = 10s, normal window 300s


def test_stale_quiet_market_is_allowed():
    history = make_stale_history()
    verdict = evaluate_gate(history, NOW, CFG)
    assert verdict.allowed, verdict.reasons
    assert verdict.metrics["jump_cents"] == 0


def test_recent_jump_blocks():
    history = make_stale_history()
    # market re-priced 5s ago: mid 41 -> 45
    history.record_quote(Quote(ts=NOW - 5, bid=44, ask=46))
    history.record_quote(Quote(ts=NOW - 1, bid=44, ask=46))
    verdict = evaluate_gate(history, NOW, CFG)
    assert not verdict.allowed
    assert "jump" in verdict.reasons


def test_volume_burst_blocks():
    history = make_stale_history()
    # goal-sized print inside the window
    history.record_trade(TradePrint(ts=NOW - 3, price=41, count=60, taker_side="yes"))
    verdict = evaluate_gate(history, NOW, CFG)
    assert not verdict.allowed
    assert "burst" in verdict.reasons


def test_already_elevated_blocks():
    # mid at 40 for most of the lookback, 46 for the last 60s: no fresh jump
    # (baseline at now-10 is already 46) but clearly elevated vs normal.
    from dpbot.market.history import MarketHistory

    history = MarketHistory()
    t = NOW - 400
    while t <= NOW:
        bid, ask = (39, 41) if t < NOW - 60 else (45, 47)
        history.record_quote(Quote(ts=t, bid=bid, ask=ask))
        t += 1.0
    verdict = evaluate_gate(history, NOW, CFG)
    assert not verdict.allowed
    assert "elevated" in verdict.reasons
    assert "jump" not in verdict.reasons


def test_wide_spread_blocks():
    history = make_stale_history(bid=40, ask=42)
    # same mid (41), spread blown out to 10
    history.record_quote(Quote(ts=NOW - 1, bid=36, ask=46))
    verdict = evaluate_gate(history, NOW, CFG)
    assert not verdict.allowed
    assert "spread" in verdict.reasons


def test_insufficient_history_blocks():
    history = make_stale_history(duration_s=100)  # < normal_window_s
    verdict = evaluate_gate(history, NOW, CFG)
    assert not verdict.allowed
    assert "insufficient_history" in verdict.reasons


def test_no_quotes_blocks():
    from dpbot.market.history import MarketHistory

    verdict = evaluate_gate(MarketHistory(), NOW, CFG)
    assert not verdict.allowed
    assert verdict.reasons == ("no_quotes",)


def test_metrics_logged_for_tuning():
    history = make_stale_history()
    verdict = evaluate_gate(history, NOW, CFG)
    for key in ("mid_now", "baseline_mid", "jump_cents", "recent_volume",
                "burst_ceiling", "elevation_cents", "spread"):
        assert key in verdict.metrics
