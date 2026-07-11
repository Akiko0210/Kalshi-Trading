from dpbot.market.book import Orderbook
from dpbot.market.history import MarketHistory
from dpbot.market.ws import route_message


def setup():
    return {"T": Orderbook("T")}, {"T": MarketHistory()}


def test_snapshot_and_delta_update_book_and_history():
    books, histories = setup()
    route_message({"type": "orderbook_snapshot",
                   "msg": {"market_ticker": "T", "yes": [[40, 10]], "no": [[58, 5]]}},
                  books, histories, now=1.0)
    assert books["T"].best_yes_ask == 42
    assert histories["T"].last_mid() == 41

    route_message({"type": "orderbook_delta",
                   "msg": {"market_ticker": "T", "side": "no", "price": 59, "delta": 3}},
                  books, histories, now=2.0)
    assert books["T"].best_yes_ask == 41


def test_ticker_records_quote():
    books, histories = setup()
    route_message({"type": "ticker",
                   "msg": {"market_ticker": "T", "yes_bid": 44, "yes_ask": 46}},
                  books, histories, now=3.0)
    assert histories["T"].last_mid() == 45


def test_trade_records_and_forwards():
    books, histories = setup()
    seen = []
    route_message({"type": "trade",
                   "msg": {"market_ticker": "T", "yes_price": 41, "count": 7,
                           "taker_side": "yes", "ts": 4.0}},
                  books, histories, now=5.0,
                  on_trade=lambda t, tr: seen.append((t, tr)))
    assert histories["T"].volume_between(0, 10) == 7
    assert seen[0][0] == "T" and seen[0][1].price == 41


def test_unknown_ticker_is_ignored():
    books, histories = setup()
    out = route_message({"type": "trade", "msg": {"market_ticker": "OTHER",
                                                  "yes_price": 41, "count": 7}},
                        books, histories, now=1.0)
    assert out == "OTHER"
    assert histories["T"].volume_between(0, 10) == 0
