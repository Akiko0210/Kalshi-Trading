from dpbot.market.history import MarketHistory
from dpbot.models import Quote, TradePrint


def test_mid_at_returns_latest_at_or_before():
    h = MarketHistory()
    h.record_quote(Quote(ts=10, bid=40, ask=42))
    h.record_quote(Quote(ts=20, bid=44, ask=46))
    assert h.mid_at(15) == 41
    assert h.mid_at(20) == 45
    assert h.mid_at(5) is None


def test_volume_and_mean_windows():
    h = MarketHistory()
    for ts, count in [(10, 5), (20, 3), (30, 7)]:
        h.record_trade(TradePrint(ts=ts, price=41, count=count, taker_side="yes"))
    for ts, mid in [(10, 40), (20, 44)]:
        h.record_quote(Quote(ts=ts, bid=mid - 1, ask=mid + 1))
    assert h.volume_between(15, 30) == 10
    assert h.mean_mid(5, 25) == 42


def test_eviction_beyond_max_age():
    h = MarketHistory(max_age_s=100)
    h.record_quote(Quote(ts=0, bid=40, ask=42))
    h.record_quote(Quote(ts=200, bid=40, ask=42))
    assert h.earliest_ts() == 200
