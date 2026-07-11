"""End-to-end (plan Phase 3 offline): a recorded stale market + one dangerous
possession + a goal spike, through gate → entry → resting TP → paper fill."""

from dpbot.recording import SessionRecorder, read_events
from dpbot.replay import replay_session

B = 1_750_000_000.0


def write_session(path, with_late_signal=False):
    with SessionRecorder(path) as rec:
        t = 0
        while t <= 400:
            rec.write({"type": "quote", "ticker": "T", "bid": 40, "ask": 42}, ts=B + t)
            if t % 10 == 0:
                rec.write({"type": "trade", "ticker": "T", "price": 41, "count": 2,
                           "taker_side": "yes"}, ts=B + t)
            t += 1
        # dangerous possession detected while the market is still stale
        rec.write({"type": "signal", "ticker": "T", "signal_id": "sig-1",
                   "danger_score": 0.8, "attacking_team": "CRO", "video_ts": 380.0},
                  ts=B + 400)
        # goal 3s later: spike prints through the resting TP
        rec.write({"type": "trade", "ticker": "T", "price": 55, "count": 60,
                   "taker_side": "yes"}, ts=B + 403)
        rec.write({"type": "quote", "ticker": "T", "bid": 49, "ask": 51}, ts=B + 403.5)
        if with_late_signal:
            # a signal arriving after the market moved must be gated out
            rec.write({"type": "signal", "ticker": "T", "signal_id": "sig-2",
                       "danger_score": 0.9, "attacking_team": "CRO",
                       "video_ts": 385.0}, ts=B + 405)


def test_stale_entry_tp_filled_by_goal_spike(tmp_path):
    events = tmp_path / "session.jsonl"
    write_session(events)
    report = replay_session(events, evlog_path=tmp_path / "ev.jsonl")
    assert report["entries"] == 1
    assert report["tp_fills"] == 1
    assert report["fizzles"] == 0
    assert report["p_fill"] == 1.0
    # 12 contracts * (48 - 42) = 72 gross, 21¢ entry taker fee, free maker exit
    assert report["net_pnl_cents"] == 51
    # per-signal EV records were persisted
    ev_records = read_events(tmp_path / "ev.jsonl")
    assert {"entry", "exit"} <= {r["event"] for r in ev_records}


def test_already_priced_signal_is_gated_out(tmp_path):
    events = tmp_path / "session.jsonl"
    write_session(events, with_late_signal=True)
    report = replay_session(events)
    assert report["entries"] == 1              # only the stale-market signal traded
    assert "jump" in report["skip_reasons"]    # the late one hit the gate
