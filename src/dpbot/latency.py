"""video_lag estimation (plan §5: latency estimator — go/no-go input).

Correlate goals seen on the delayed video with the market spikes the same
goals caused. The market itself reacts with some delay after the real
event, so ``video_goal_ts − spike_ts`` slightly *underestimates* true
video lag — which is the conservative direction for sizing the gate
window W (a too-small W would miss reactions; an underestimate here makes
W smaller ⇒ pair it with GateConfig.margin_s).
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median, quantiles

from dpbot.models import Quote


@dataclass(frozen=True)
class LagEstimate:
    n_pairs: int
    median_s: float
    p10_s: float
    p90_s: float
    pairs: list[tuple[float, float]]   # (spike_ts, video_goal_ts)


def detect_spikes(
    quotes: list[Quote],
    jump_cents: float = 5.0,
    window_s: float = 10.0,
    refractory_s: float = 60.0,
) -> list[float]:
    """Times where the mid moved ≥ jump_cents within window_s (goal-sized)."""
    spikes: list[float] = []
    for i, q in enumerate(quotes):
        if q.mid is None:
            continue
        j = i - 1
        while j >= 0 and quotes[j].ts >= q.ts - window_s:
            prev = quotes[j]
            if prev.mid is not None and abs(q.mid - prev.mid) >= jump_cents:
                if not spikes or q.ts - spikes[-1] > refractory_s:
                    spikes.append(q.ts)
                break
            j -= 1
    return spikes


def estimate_video_lag(
    video_goal_ts: list[float],
    spike_ts: list[float],
    max_pair_gap_s: float = 120.0,
) -> LagEstimate | None:
    """Pair each video goal with the latest spike that preceded it."""
    pairs: list[tuple[float, float]] = []
    for vg in sorted(video_goal_ts):
        candidates = [s for s in spike_ts if s <= vg and vg - s <= max_pair_gap_s]
        if candidates:
            pairs.append((max(candidates), vg))
    if not pairs:
        return None
    lags = [vg - s for s, vg in pairs]
    if len(lags) >= 3:
        qs = quantiles(lags, n=10)
        p10, p90 = qs[0], qs[-1]
    else:
        p10, p90 = min(lags), max(lags)
    return LagEstimate(
        n_pairs=len(pairs),
        median_s=median(lags),
        p10_s=p10,
        p90_s=p90,
        pairs=pairs,
    )
