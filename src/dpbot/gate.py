"""The already-priced gate (plan §1) — the component that decides whether
every trade is +EV or a fee-bleeding coin flip.

Entry is allowed only if ALL hold at signal time:

- **no jump**: current mid ≈ mid as of ``now − W`` where
  ``W = video_lag + margin``. The real-world event we just saw on video
  happened ~video_lag ago; if the market were going to react, it would
  have started by now.
- **no burst**: trade volume in the last W seconds is within normal range
  (no goal-sized print already went through).
- **not elevated**: current mid is not already high vs a longer lookback
  (an earlier attack/goal is already priced).
- **spread sane**: bid/ask spread inside a max threshold.

Missing history blocks entry (conservative). Chase protection — abort if
mid moved between signal and fill attempt — lives in the engine because it
must be re-checked at order time, not signal time.

Tuning is the whole game (plan §1): tune these thresholds offline on
recorded market+video pairs via ``dpbot.replay``, not by guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dpbot.market.history import MarketHistory


@dataclass(frozen=True)
class GateConfig:
    video_lag_s: float = 8.0        # measured, not guessed — see dpbot.latency
    margin_s: float = 2.0
    max_jump_cents: float = 1.0
    burst_multiple: float = 3.0     # recent vol rate vs normal rate
    burst_min_contracts: int = 25   # recent volume below this is never a burst
    normal_window_s: float = 300.0  # lookback defining "normal" volume + level
    max_elevation_cents: float = 4.0
    max_spread_cents: int = 6
    max_chase_cents: float = 1.0    # engine: mid move signal→fill attempt

    @property
    def window_s(self) -> float:
        return self.video_lag_s + self.margin_s


@dataclass(frozen=True)
class GateVerdict:
    allowed: bool
    reasons: tuple[str, ...]            # failed checks, empty when allowed
    metrics: dict = field(default_factory=dict)  # every input, for the EV log


def evaluate_gate(history: MarketHistory, now: float, cfg: GateConfig) -> GateVerdict:
    reasons: list[str] = []
    metrics: dict = {"now": now, "window_s": cfg.window_s}

    quote = history.last_quote()
    if quote is None or quote.mid is None:
        return GateVerdict(False, ("no_quotes",), metrics)

    mid_now = quote.mid
    metrics["mid_now"] = mid_now
    metrics["spread"] = quote.spread

    if quote.spread is not None and quote.spread > cfg.max_spread_cents:
        reasons.append("spread")

    w_start = now - cfg.window_s
    normal_start = now - cfg.normal_window_s

    earliest = history.earliest_ts()
    if earliest is None or earliest > normal_start:
        # Not enough lookback to know what "normal" is — stand down.
        reasons.append("insufficient_history")
        return GateVerdict(False, tuple(reasons), metrics)

    baseline_mid = history.mid_at(w_start)
    metrics["baseline_mid"] = baseline_mid
    if baseline_mid is None:
        reasons.append("insufficient_history")
        return GateVerdict(False, tuple(reasons), metrics)

    jump = abs(mid_now - baseline_mid)
    metrics["jump_cents"] = jump
    if jump > cfg.max_jump_cents:
        reasons.append("jump")

    recent_vol = history.volume_between(w_start, now)
    normal_span = cfg.normal_window_s - cfg.window_s
    normal_vol = history.volume_between(normal_start, w_start)
    normal_rate = normal_vol / normal_span if normal_span > 0 else 0.0
    burst_ceiling = max(cfg.burst_min_contracts, cfg.burst_multiple * normal_rate * cfg.window_s)
    metrics["recent_volume"] = recent_vol
    metrics["normal_rate_per_s"] = normal_rate
    metrics["burst_ceiling"] = burst_ceiling
    if recent_vol > burst_ceiling:
        reasons.append("burst")

    base_mean = history.mean_mid(normal_start, w_start)
    metrics["base_mean_mid"] = base_mean
    if base_mean is None:
        reasons.append("insufficient_history")
    else:
        elevation = mid_now - base_mean
        metrics["elevation_cents"] = elevation
        if elevation > cfg.max_elevation_cents:
            reasons.append("elevated")

    return GateVerdict(not reasons, tuple(reasons), metrics)
