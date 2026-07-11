"""Calibrated danger score (plan §2) — the primary trade trigger.

``DangerModel`` turns pitch-coordinate state into a raw score via a
logistic over simple tactical features; ``PlattCalibrator`` maps raw
scores to empirical P(goal within horizon), fit on historical possession →
outcome pairs. Calibration matters more than raw accuracy (plan §5): a
0.7 must mean ~70%, because sizing is proportional to the score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dpbot.perception.homography import PITCH_LENGTH_M, PITCH_WIDTH_M


@dataclass(frozen=True)
class PitchState:
    """One moment in pitch coordinates (meters). ``attack_direction`` is +1
    when the possessing team attacks toward x = PITCH_LENGTH_M, −1 toward
    x = 0."""

    ts: float
    video_ts: float
    ball_xy: tuple[float, float]
    attacking_team: str
    attack_direction: int
    attackers: np.ndarray        # (N, 2) outfield attacker positions
    defenders: np.ndarray        # (M, 2) defending team incl. GK
    possessor_xy: tuple[float, float] | None = None


def _flip(state: PitchState) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Normalize so the attack always runs toward x = PITCH_LENGTH_M."""

    def f(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if state.attack_direction < 0:
            pts = np.column_stack([PITCH_LENGTH_M - pts[:, 0], pts[:, 1]])
        return pts

    ball = f(np.array([state.ball_xy]))[0]
    poss = f(np.array([state.possessor_xy]))[0] if state.possessor_xy is not None else None
    return ball, f(state.attackers), f(state.defenders), poss


def _squash(x: float, scale: float) -> float:
    return math.tanh(x / scale)


def danger_features(state: PitchState, prev: PitchState | None = None) -> np.ndarray:
    """Feature vector, all roughly in [-1, 1]:

    0. proximity      — ball distance to goal center, inverted
    1. depth          — how deep into the attacking half the ball is
    2. beyond_line    — possessor past the second-last defender (meters, squashed)
    3. overload       — attackers past the ball minus defenders between ball and goal
    4. centrality     — ball's lateral closeness to the goal axis
    5. goalward_speed — ball speed toward goal (m/s, squashed; 0 without prev)
    """
    ball, attackers, defenders, poss = _flip(state)
    goal = np.array([PITCH_LENGTH_M, PITCH_WIDTH_M / 2])

    dist_goal = float(np.linalg.norm(ball - goal))
    proximity = 1.0 - min(dist_goal / 60.0, 1.0)

    depth = max(0.0, (ball[0] - PITCH_LENGTH_M / 2) / (PITCH_LENGTH_M / 2))

    if len(defenders) >= 2:
        second_last_x = float(np.sort(defenders[:, 0])[-2])
    elif len(defenders) == 1:
        second_last_x = float(defenders[0, 0])
    else:
        second_last_x = PITCH_LENGTH_M
    ref_x = poss[0] if poss is not None else ball[0]
    beyond_line = _squash(ref_x - second_last_x, 5.0)

    ahead = int(np.sum(attackers[:, 0] > ball[0])) if len(attackers) else 0
    between = int(np.sum((defenders[:, 0] > ball[0]) & (defenders[:, 0] < goal[0]))) if len(defenders) else 0
    overload = _squash(float(ahead - between + 1), 2.0)

    centrality = 1.0 - min(abs(ball[1] - goal[1]) / (PITCH_WIDTH_M / 2), 1.0)

    goalward_speed = 0.0
    if prev is not None and state.ts > prev.ts:
        prev_ball = _flip(prev)[0]
        d_prev = float(np.linalg.norm(prev_ball - goal))
        goalward_speed = _squash((d_prev - dist_goal) / (state.ts - prev.ts), 8.0)

    return np.array([proximity, depth, beyond_line, overload, centrality, goalward_speed])


@dataclass
class DangerModel:
    """Logistic over :func:`danger_features`. Default weights are a
    hand-tuned prior; refit on labeled possessions before trusting sizing."""

    weights: np.ndarray = field(
        default_factory=lambda: np.array([2.2, 1.0, 1.6, 1.2, 0.8, 1.0])
    )
    bias: float = -3.2

    def raw_score(self, features: np.ndarray) -> float:
        z = float(self.weights @ features) + self.bias
        return 1.0 / (1.0 + math.exp(-z))

    def score_state(self, state: PitchState, prev: PitchState | None = None) -> float:
        return self.raw_score(danger_features(state, prev))


class PlattCalibrator:
    """Sigmoid calibration p = σ(a·s + b), fit by Newton–Raphson logistic
    regression on (raw_score, outcome∈{0,1}) pairs."""

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a = a
        self.b = b

    def fit(self, scores: np.ndarray, outcomes: np.ndarray, iters: int = 100) -> "PlattCalibrator":
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(outcomes, dtype=np.float64)
        a, b = 1.0, 0.0
        for _ in range(iters):
            z = a * s + b
            p = 1.0 / (1.0 + np.exp(-z))
            g = np.array([np.sum((p - y) * s), np.sum(p - y)])
            w = p * (1 - p) + 1e-9
            hess = np.array([
                [np.sum(w * s * s), np.sum(w * s)],
                [np.sum(w * s), np.sum(w)],
            ])
            try:
                step = np.linalg.solve(hess, g)
            except np.linalg.LinAlgError:
                break
            a, b = a - step[0], b - step[1]
            if np.abs(step).max() < 1e-10:
                break
        self.a, self.b = float(a), float(b)
        return self

    def transform(self, raw: float) -> float:
        return 1.0 / (1.0 + math.exp(-(self.a * raw + self.b)))


def reliability_table(
    scores: np.ndarray, outcomes: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    """Calibration check (plan Phase 1 exit): per-bin predicted vs observed."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (s >= lo) & (s < hi) if hi < 1 else (s >= lo) & (s <= hi)
        if not mask.any():
            continue
        rows.append({
            "bin_low": float(lo),
            "bin_high": float(hi),
            "n": int(mask.sum()),
            "mean_score": float(s[mask].mean()),
            "observed_rate": float(y[mask].mean()),
        })
    return rows
