"""Secondary offside read (plan §2, §6): P_offside + confidence for the
fade overlay and for flagging goals likely to be disallowed.

An attacker is offside only if, at the moment the ball is played, they are
beyond both the second-last defender and the ball, in the opponent's half.
Positions carry homography + detection noise, so the read is a sigmoid
over the margin in meters rather than a hard line call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dpbot.perception.danger import PitchState, _flip
from dpbot.perception.homography import PITCH_LENGTH_M


@dataclass(frozen=True)
class OffsideRead:
    p_offside: float
    confidence: float   # 0..1, higher when the margin dwarfs the noise
    margin_m: float     # + means beyond the line (offside side)


def offside_read(
    state: PitchState,
    receiver_xy: tuple[float, float],
    position_noise_m: float = 0.75,
) -> OffsideRead:
    """Evaluate at the kick moment, for the intended receiver."""
    ball, _, defenders, _ = _flip(state)
    rx = receiver_xy[0]
    if state.attack_direction < 0:
        rx = PITCH_LENGTH_M - rx

    if len(defenders) >= 2:
        second_last_x = float(np.sort(defenders[:, 0])[-2])
    elif len(defenders) == 1:
        second_last_x = float(defenders[0, 0])
    else:
        second_last_x = PITCH_LENGTH_M

    # Must be beyond the defender line AND the ball AND in the opponent half.
    line_x = max(second_last_x, float(ball[0]), PITCH_LENGTH_M / 2)
    margin = rx - line_x

    p = 1.0 / (1.0 + math.exp(-margin / max(position_noise_m, 1e-6)))
    confidence = min(abs(margin) / (3.0 * position_noise_m), 1.0)
    return OffsideRead(p_offside=p, confidence=confidence, margin_m=margin)
