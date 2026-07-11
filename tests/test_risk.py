from dpbot.risk import RiskConfig, RiskManager


def test_sizing_ramps_with_danger_score():
    r = RiskManager(RiskConfig(max_contracts_per_trade=20, min_contracts_per_trade=1,
                               size_score_floor=0.55))
    assert r.size_for(0.4) == 0
    assert r.size_for(0.55) == 1
    assert r.size_for(1.0) == 20
    assert 1 < r.size_for(0.8) < 20


def test_open_position_and_trade_caps():
    r = RiskManager(RiskConfig(max_open_positions=1, max_trades_per_day=2))
    assert r.can_enter() == (True, None)
    r.on_entry()
    assert r.can_enter() == (False, "max_open_positions")
    r.on_exit(pnl_cents=-10)
    assert r.can_enter() == (True, None)
    r.on_entry()
    r.on_exit(pnl_cents=5)
    assert r.can_enter() == (False, "max_trades_per_day")


def test_daily_loss_cap_trips_kill_switch():
    r = RiskManager(RiskConfig(max_daily_loss_cents=100))
    r.on_entry()
    r.on_exit(pnl_cents=-120)
    assert r.killed
    ok, reason = r.can_enter()
    assert not ok and reason.startswith("kill_switch")


def test_manual_kill_switch():
    r = RiskManager(RiskConfig())
    r.trip_kill_switch("operator")
    assert r.can_enter() == (False, "kill_switch:operator")
