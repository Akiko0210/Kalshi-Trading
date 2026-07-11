"""FrameStateBuilder: detections → PitchState, with stub vision components."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dpbot.perception.detection import Detection
from dpbot.perception.homography import ViewTransformer
from dpbot.perception.statebuilder import (
    FrameStateBuilder,
    StateBuilderConfig,
    load_keypoints_file,
)
from dpbot.video.frame_source import Frame

# Identity-scale homography: image pixels 10:1 to pitch meters.
SRC = np.array([[0, 0], [1050, 0], [1050, 680], [0, 680]], dtype=float)
DST = np.array([[0, 0], [105, 0], [105, 68], [0, 68]], dtype=float)


def player(x_m: float, y_m: float, track_id: int) -> Detection:
    """A 2m-tall player whose feet land at (x_m, y_m) on the pitch."""
    x, y = x_m * 10, y_m * 10
    return Detection((x - 5, y - 40, x + 5, y), 0.9, "player", track_id)


def ball(x_m: float, y_m: float) -> Detection:
    x, y = x_m * 10, y_m * 10
    return Detection((x - 2, y - 2, x + 2, y + 2), 0.7, "ball")


class ScriptedDetector:
    def __init__(self, script: list[list[Detection]]) -> None:
        self.script = script
        self.i = 0

    def detect(self, image) -> list[Detection]:
        dets = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return dets


def assigner_by_track(frame: Frame, players: list[Detection]) -> list[int]:
    """Even track ids are cluster 0 (CRO), odd are cluster 1 (POR)."""
    return [d.track_id % 2 for d in players]


def make_builder(script, cfg=None, assigner=assigner_by_track) -> FrameStateBuilder:
    return FrameStateBuilder(
        detector=ScriptedDetector(script),
        team_assigner=assigner,
        transformer=ViewTransformer(SRC, DST),
        team_by_cluster={0: "CRO", 1: "POR"},
        attack_direction_by_team={"CRO": 1, "POR": -1},
        cfg=cfg,
    )


def frame(i: int, video_ts: float) -> Frame:
    return Frame(index=i, video_ts=video_ts, wall_ts=1000.0 + video_ts, image=None)


CRO_ATTACK = [
    player(80, 34, 0), player(75, 30, 2),          # CRO (cluster 0)
    player(85, 30, 1), player(85, 40, 3), player(102, 34, 5),  # POR
    ball(80, 34.3),
]


def test_builds_state_with_possession_and_sides():
    builder = make_builder([CRO_ATTACK])
    state = builder.process(frame(0, 0.0))
    assert state is not None
    assert state.attacking_team == "CRO"
    assert state.attack_direction == 1
    assert len(state.attackers) == 2 and len(state.defenders) == 3
    # Feet map through the 10:1 homography back to meters.
    assert state.possessor_xy == pytest.approx((80.0, 34.0), abs=0.1)
    assert state.ball_xy == pytest.approx((80.0, 34.3), abs=0.1)


def test_no_ball_and_no_memory_returns_none():
    no_ball = [d for d in CRO_ATTACK if d.class_name != "ball"]
    builder = make_builder([no_ball])
    assert builder.process(frame(0, 0.0)) is None


def test_ball_memory_coasts_then_expires():
    no_ball = [d for d in CRO_ATTACK if d.class_name != "ball"]
    builder = make_builder([CRO_ATTACK, no_ball, no_ball])
    assert builder.process(frame(0, 0.0)) is not None
    assert builder.process(frame(1, 1.0)) is not None       # within 1.5s memory
    assert builder.process(frame(2, 3.0)) is None           # memory expired


def test_possession_radius_blocks_loose_ball():
    loose = [d for d in CRO_ATTACK if d.class_name != "ball"] + [ball(50, 10)]
    builder = make_builder([loose])
    assert builder.process(frame(0, 0.0)) is None


def test_min_players_threshold():
    sparse = [player(80, 34, 0), player(85, 30, 1), ball(80, 34.3)]
    builder = make_builder([sparse], cfg=StateBuilderConfig(min_players=4))
    assert builder.process(frame(0, 0.0)) is None


def test_flip_directions_at_half_time():
    builder = make_builder([CRO_ATTACK, CRO_ATTACK])
    assert builder.process(frame(0, 0.0)).attack_direction == 1
    builder.flip_directions()
    assert builder.process(frame(1, 1.0)).attack_direction == -1


def test_assigner_not_ready_returns_none():
    builder = make_builder([CRO_ATTACK], assigner=lambda f, p: None)
    assert builder.process(frame(0, 0.0)) is None


def test_load_keypoints_named_and_explicit(tmp_path):
    named = tmp_path / "named.json"
    named.write_text(json.dumps({"image": {
        "corner_bl": [0, 0], "corner_br": [1050, 0],
        "corner_tr": [1050, 680], "corner_tl": [0, 680],
    }}))
    src, dst = load_keypoints_file(named)
    assert src.shape == (4, 2) and dst.shape == (4, 2)
    assert [105.0, 68.0] in dst.tolist()

    explicit = tmp_path / "explicit.json"
    explicit.write_text(json.dumps({"image": SRC.tolist(), "pitch": DST.tolist()}))
    src2, dst2 = load_keypoints_file(explicit)
    assert np.allclose(src2, SRC) and np.allclose(dst2, DST)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"image": {"nowhere": [0, 0]}}))
    with pytest.raises(ValueError, match="unknown pitch keypoint"):
        load_keypoints_file(bad)
