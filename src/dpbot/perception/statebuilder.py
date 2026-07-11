"""Frame → PitchState: the video-side glue for Phase 2 (live perception).

Wires detector output through team assignment and the homography into the
pitch-coordinate ``PitchState`` that the danger model scores. Everything
here is dependency-light and driven by injected callables so it tests
with stubs; the vision-extra pieces (OpenCV frames, YOLO, color k-means)
plug in from the CLI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from dpbot.perception.danger import PitchState
from dpbot.perception.detection import (
    CLASS_BALL,
    CLASS_GOALKEEPER,
    CLASS_PLAYER,
    Detection,
    Detector,
)
from dpbot.perception.homography import PITCH_KEYPOINTS, ViewTransformer
from dpbot.perception.shotfilter import ShotFilter
from dpbot.perception.teams import TeamClassifier
from dpbot.video.frame_source import Frame

# Maps (frame, player detections) -> cluster id per player, or None while
# not yet ready (e.g. during classifier warm-up).
TeamAssigner = Callable[[Frame, list[Detection]], list[int] | None]


@dataclass(frozen=True)
class StateBuilderConfig:
    possession_radius_m: float = 3.0   # nearest player within this owns the ball
    ball_memory_s: float = 1.5         # coast on the last seen ball position
    min_players: int = 4               # below this the state is too sparse to score


def load_keypoints_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Image↔pitch correspondences for the homography.

    Two accepted JSON shapes:
      {"image": [[x, y], ...], "pitch": [[x, y], ...]}          (explicit)
      {"image": {"corner_bl": [x, y], ...}}                     (named — pitch
        coords looked up in PITCH_KEYPOINTS)
    """
    data = json.loads(Path(path).read_text())
    image = data["image"]
    if isinstance(image, dict):
        names = list(image)
        unknown = [n for n in names if n not in PITCH_KEYPOINTS]
        if unknown:
            raise ValueError(f"unknown pitch keypoint names: {unknown} "
                             f"(known: {sorted(PITCH_KEYPOINTS)})")
        src = np.array([image[n] for n in names], dtype=np.float64)
        dst = np.array([PITCH_KEYPOINTS[n] for n in names], dtype=np.float64)
    else:
        src = np.array(image, dtype=np.float64)
        dst = np.array(data["pitch"], dtype=np.float64)
    if len(src) < 4:
        raise ValueError("need >= 4 keypoint correspondences")
    return src, dst


def _crop(image: np.ndarray, xyxy: tuple[float, float, float, float]) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(max(v, 0)) for v in xyxy)
    return image[min(y1, h):min(y2, h), min(x1, w):min(x2, w)]


class CropTeamAssigner:
    """TeamAssigner backed by a crop classifier (color k-means for v1).

    Collects player crops for ``warmup_frames`` frames, fits once, then
    predicts. Returns None (no state) until fitted — the first seconds of
    a match feed are calibration, not trading signal.
    """

    def __init__(self, classifier: TeamClassifier, warmup_frames: int = 30) -> None:
        self.classifier = classifier
        self.warmup_frames = warmup_frames
        self._warmup_crops: list[np.ndarray] = []
        self._frames_seen = 0
        self._fitted = False

    def __call__(self, frame: Frame, players: list[Detection]) -> list[int] | None:
        if frame.image is None:
            return None
        crops = [c for d in players if (c := _crop(frame.image, d.xyxy)).size > 0]
        if len(crops) != len(players):
            return None
        if not self._fitted:
            self._warmup_crops.extend(crops)
            self._frames_seen += 1
            if self._frames_seen >= self.warmup_frames and len(self._warmup_crops) >= 2:
                self.classifier.fit(self._warmup_crops)
                self._fitted = True
                self._warmup_crops.clear()
            return None
        return self.classifier.predict(crops)


class FrameStateBuilder:
    """detector + team assigner + homography → PitchState per frame.

    ``team_by_cluster`` names the two k-means clusters (verify against the
    video and swap if the classifier picked them the other way round);
    ``attack_direction_by_team`` is +1 toward x = 105 m, −1 toward x = 0,
    and must be flipped at half-time by the caller (see ``flip_directions``).
    """

    def __init__(
        self,
        detector: Detector,
        team_assigner: TeamAssigner,
        transformer: ViewTransformer,
        team_by_cluster: dict[int, str],
        attack_direction_by_team: dict[str, int],
        cfg: StateBuilderConfig | None = None,
        shot_filter: ShotFilter | None = None,
    ) -> None:
        self.detector = detector
        self.team_assigner = team_assigner
        self.transformer = transformer
        self.team_by_cluster = team_by_cluster
        self.attack_direction_by_team = dict(attack_direction_by_team)
        self.cfg = cfg or StateBuilderConfig()
        self.shot_filter = shot_filter
        self._last_ball: tuple[float, tuple[float, float]] | None = None  # (video_ts, xy)

    def flip_directions(self) -> None:
        """Call at half-time: teams swap ends."""
        for team in self.attack_direction_by_team:
            self.attack_direction_by_team[team] *= -1

    def process(self, frame: Frame) -> PitchState | None:
        if self.shot_filter is not None and frame.image is not None:
            ok, _ = self.shot_filter.check_frame(frame.image)
            if not ok:
                return None
        detections = self.detector.detect(frame.image)
        players = [d for d in detections if d.class_name in (CLASS_PLAYER, CLASS_GOALKEEPER)]
        if len(players) < self.cfg.min_players:
            return None
        if self.shot_filter is not None and frame.image is not None:
            ok, _ = self.shot_filter.check_players(
                frame.image.shape[0], [d.xyxy for d in players])
            if not ok:
                return None

        clusters = self.team_assigner(frame, players)
        if clusters is None or len(clusters) != len(players):
            return None

        feet = np.array([d.bottom_center for d in players], dtype=np.float64)
        pitch_pts = self.transformer.transform_points(feet)

        ball_xy = self._ball_position(frame, detections)
        if ball_xy is None:
            return None

        # Possession: nearest player to the ball, inside the radius.
        dists = np.linalg.norm(pitch_pts - np.asarray(ball_xy), axis=1)
        nearest = int(dists.argmin())
        if dists[nearest] > self.cfg.possession_radius_m:
            return None
        team = self.team_by_cluster.get(clusters[nearest])
        direction = self.attack_direction_by_team.get(team) if team else None
        if team is None or direction is None:
            return None

        mask = np.array([self.team_by_cluster.get(c) == team for c in clusters])
        return PitchState(
            ts=frame.wall_ts,
            video_ts=frame.video_ts,
            ball_xy=ball_xy,
            attacking_team=team,
            attack_direction=direction,
            attackers=pitch_pts[mask],
            defenders=pitch_pts[~mask],
            possessor_xy=(float(pitch_pts[nearest][0]), float(pitch_pts[nearest][1])),
        )

    def _ball_position(
        self, frame: Frame, detections: Sequence[Detection]
    ) -> tuple[float, float] | None:
        balls = [d for d in detections if d.class_name == CLASS_BALL]
        if balls:
            best = max(balls, key=lambda d: d.confidence)
            x1, y1, x2, y2 = best.xyxy
            pt = self.transformer.transform_points(
                np.array([[(x1 + x2) / 2, (y1 + y2) / 2]])
            )[0]
            xy = (float(pt[0]), float(pt[1]))
            self._last_ball = (frame.video_ts, xy)
            return xy
        # Small/fast/blurred ball drops out constantly (plan §5) — coast
        # briefly on the last known position.
        if self._last_ball is not None:
            seen_ts, xy = self._last_ball
            if frame.video_ts - seen_ts <= self.cfg.ball_memory_s:
                return xy
        return None
