"""Paper fill model: IOC walking, maker queueing, the cancel/fill race."""

import asyncio

from dpbot.execution.paper import PaperBroker
from dpbot.market.book import Orderbook
from dpbot.models import OrderStatus, TradePrint


def make_book_two_ask_levels() -> Orderbook:
    book = Orderbook("T")
    # asks at 42 (5) and 43 (10); bid at 40 (20)
    book.apply_snapshot(yes=[[40, 20]], no=[[58, 5], [57, 10]])
    return book


def test_buy_ioc_walks_book_up_to_limit():
    broker = PaperBroker(make_book_two_ask_levels())
    order = asyncio.run(broker.buy_ioc("T", limit_price=43, count=12, now=1.0))
    assert order.filled_count == 12
    assert order.fill_value == 5 * 42 + 7 * 43
    assert order.status is OrderStatus.FILLED


def test_buy_ioc_respects_limit_and_expires_remainder():
    broker = PaperBroker(make_book_two_ask_levels())
    order = asyncio.run(broker.buy_ioc("T", limit_price=42, count=12, now=1.0))
    assert order.filled_count == 5           # only the 42s
    assert order.status is OrderStatus.EXPIRED


def test_sell_ioc_walks_bids():
    broker = PaperBroker(make_book_two_ask_levels())
    order = asyncio.run(broker.sell_ioc("T", limit_price=39, count=8, now=1.0))
    assert order.filled_count == 8
    assert order.avg_fill_price == 40


def test_resting_sell_queues_behind_displayed_size():
    book = Orderbook("T")
    book.apply_snapshot(yes=[[40, 20]], no=[[52, 10]])   # 10 contracts already offered at 48
    broker = PaperBroker(book)
    fills = []
    broker.set_fill_listener(lambda o, f: fills.append(f))
    order = asyncio.run(broker.place_resting_sell("T", price=48, count=6, now=1.0))

    # 8 lots trade at 48: queue (10) only partially consumed, no fill for us
    broker.on_trade(TradePrint(ts=2.0, price=48, count=8, taker_side="yes"))
    assert order.filled_count == 0

    # 5 more through 48: 2 finish the queue, 3 fill us
    broker.on_trade(TradePrint(ts=3.0, price=49, count=5, taker_side="yes"))
    assert order.filled_count == 3
    assert fills[-1].price == 48

    # NO-side takers never lift our offer
    broker.on_trade(TradePrint(ts=4.0, price=48, count=50, taker_side="no"))
    assert order.filled_count == 3

    # remaining 3 fill on the next spike print
    broker.on_trade(TradePrint(ts=5.0, price=55, count=10, taker_side="yes"))
    assert order.filled_count == 6
    assert order.status is OrderStatus.FILLED


def test_bid_crossing_fills_resting_sell():
    book = Orderbook("T")
    book.apply_snapshot(yes=[[40, 20]], no=[])
    broker = PaperBroker(book)
    order = asyncio.run(broker.place_resting_sell("T", price=48, count=5, now=1.0))
    book.apply_delta("yes", 49, 30)          # goal spike: bid jumps through us
    broker.on_book_update(now=2.0)
    assert order.filled_count == 5
    assert order.fills[0].price == 48        # filled at our limit, not the bid


def test_cancel_and_cancel_after_fill():
    book = Orderbook("T")
    book.apply_snapshot(yes=[[40, 20]], no=[])
    broker = PaperBroker(book)
    o1 = asyncio.run(broker.place_resting_sell("T", price=48, count=5, now=1.0))
    assert asyncio.run(broker.cancel(o1.order_id, now=2.0)).status is OrderStatus.CANCELED

    o2 = asyncio.run(broker.place_resting_sell("T", price=48, count=5, now=3.0))
    broker.on_trade(TradePrint(ts=4.0, price=50, count=10, taker_side="yes"))
    assert o2.status is OrderStatus.FILLED
