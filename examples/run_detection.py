"""Test the detection path with no Kalshi keys, no GPU, no video.

Feeds scripted pitch-coordinate states (as if they came out of
detection + homography) through the danger model and signal emitter, and
prints the DangerSignals the trading engine would receive.

    .venv/bin/python examples/run_detection.py

To test on real video instead, install the vision extra
(`uv pip install -e '.[vision]'`) and swap the scripted states for a loop
over OpenCVSource frames → UltralyticsDetector → ViewTransformer →
PitchState. The scoring/emission code below is identical either way.
"""

from __future__ import annotations

import numpy as np

from dpbot.perception.danger import DangerModel, PitchState
from dpbot.perception.offside import offside_read
from dpbot.perception.pipeline import PerceptionPipeline, SignalEmitter

# One dangerous CRO possession developing over ~2s: ball driven from
# midfield to the edge of the box, attacker breaking the defensive line.
FRAMES = [
    # (video_ts, ball_xy, possessor_xy, attackers, defenders)
    (0.0, (55, 34), (55, 34), [[55, 34], [60, 20]], [[70, 30], [72, 40], [102, 34]]),
    (0.5, (68, 33), (68, 33), [[68, 33], [74, 25]], [[75, 30], [76, 40], [102, 34]]),
    (1.0, (80, 34), (80, 34), [[82, 32], [78, 28]], [[79, 30], [80, 40], [102, 34]]),
    (1.5, (90, 35), (90, 35), [[92, 33], [88, 30]], [[86, 30], [87, 40], [102, 34]]),
    (2.0, (30, 34), (30, 34), [[30, 34]], [[45, 30], [50, 40], [102, 34]]),  # cleared: fizzle
]


def main() -> None:
    pipeline = PerceptionPipeline(
        model=DangerModel(),           # prior weights; calibrate on real data later
        calibrator=None,               # no Platt calibrator fit yet
        emitter=SignalEmitter(ticker_by_team={"CRO": "KXWC26-CRO"}),
    )

    wall = 1_750_000_000.0             # stand-in wall clock
    print(f"{'video_ts':>8}  {'danger':>6}  {'p_off':>5}  signal")
    for video_ts, ball, poss, att, dfn in FRAMES:
        state = PitchState(
            ts=wall + video_ts, video_ts=video_ts, ball_xy=ball,
            attacking_team="CRO", attack_direction=1, possessor_xy=poss,
            attackers=np.array(att, dtype=float),
            defenders=np.array(dfn, dtype=float),
        )
        raw = pipeline.model.score_state(state, pipeline._prev_state)
        off = offside_read(state, receiver_xy=poss)
        sig = pipeline.process_state(state, now=wall + video_ts)
        sid = sig.signal_id if sig else "-- (below emit floor)"
        print(f"{video_ts:8.1f}  {raw:6.2f}  {off.p_offside:5.2f}  {sid}")


if __name__ == "__main__":
    main()
