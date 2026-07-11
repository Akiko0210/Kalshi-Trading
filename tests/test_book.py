from dpbot.market.book import Orderbook


def test_snapshot_and_quote():
    book = Orderbook("T")
    book.apply_snapshot(yes=[[40, 10], [39, 5]], no=[[58, 7], [57, 3]])
    assert book.best_yes_bid == 40
    assert book.best_yes_ask == 42  # 100 - 58
    q = book.quote(ts=1.0)
    assert q.mid == 41
    assert q.spread == 2


def test_delta_updates_and_level_removal():
    book = Orderbook("T")
    book.apply_snapshot(yes=[[40, 10]], no=[[58, 7]])
    book.apply_delta("yes", 40, -10)          # bid level wiped
    assert book.best_yes_bid is None
    book.apply_delta("no", 59, 4)             # tighter ask appears
    assert book.best_yes_ask == 41


def test_ask_walk_order_and_depth():
    book = Orderbook("T")
    book.apply_snapshot(yes=[], no=[[58, 5], [57, 10]])  # asks at 42 and 43
    assert list(book.asks()) == [(42, 5), (43, 10)]
    assert book.ask_depth_at(42) == 5
    assert book.ask_depth_at(48) == 0


def test_empty_book_quote():
    book = Orderbook("T")
    q = book.quote(ts=0.0)
    assert q.bid is None and q.ask is None and q.mid is None
