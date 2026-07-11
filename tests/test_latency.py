from dpbot.latency import detect_spikes, estimate_video_lag
from dpbot.models import Quote


def quotes_with_spike(spike_at=100.0, pre_mid=40, post_mid=50, end=200.0):
    quotes = []
    t = 0.0
    while t <= end:
        mid = pre_mid if t < spike_at else post_mid
        quotes.append(Quote(ts=t, bid=mid - 1, ask=mid + 1))
        t += 1.0
    return quotes


def test_detect_goal_sized_spike():
    spikes = detect_spikes(quotes_with_spike(), jump_cents=5.0, window_s=10.0)
    assert spikes == [100.0]


def test_no_spike_in_flat_market():
    assert detect_spikes(quotes_with_spike(post_mid=41)) == []


def test_estimate_video_lag_pairs_goal_after_spike():
    est = estimate_video_lag(video_goal_ts=[108.0], spike_ts=[100.0])
    assert est is not None
    assert est.median_s == 8.0
    assert est.pairs == [(100.0, 108.0)]


def test_unpairable_goal_returns_none():
    # spike 10 minutes before the video goal is a different event
    assert estimate_video_lag([700.0], [100.0], max_pair_gap_s=120.0) is None


def test_multiple_goals_median():
    est = estimate_video_lag([108.0, 310.0, 512.0], [100.0, 300.0, 505.0])
    assert est.n_pairs == 3
    assert est.median_s == 8.0
