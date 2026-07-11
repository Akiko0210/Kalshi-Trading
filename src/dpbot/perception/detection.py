"""Player/ball detection interface (plan §5: `roboflow/sports` backbone).

The trading core only depends on the ``Detector`` protocol; the
Ultralytics-backed implementation is optional so the repo installs and
tests without a GPU. Install extras with ``pip install -e '.[vision]'``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

CLASS_BALL = "ball"
CLASS_PLAYER = "player"
CLASS_GOALKEEPER = "goalkeeper"
CLASS_REFEREE = "referee"


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_name: str
    track_id: int | None = None

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Foot point — the image point to push through the homography."""
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, y2)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class StubDetector:
    """Returns scripted detections; for tests and pipeline dry-runs."""

    def __init__(self, script: Sequence[list[Detection]]) -> None:
        self._script = list(script)
        self._i = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._i >= len(self._script):
            return []
        out = self._script[self._i]
        self._i += 1
        return out


class UltralyticsDetector:
    """YOLO (v8/v9/v11 or RF-DETR via ultralytics API) player/ball detector.

    The ball is tiny (~8 px in a 1080p wide shot at imgsz 640) and needs
    different treatment from players: ``imgsz`` controls inference
    resolution and ``ball_conf`` sets a lower confidence floor for the
    ball class only — both measured on real broadcast footage to lift
    ball recall without spamming player false-positives.
    """

    def __init__(self, model_path: str, class_map: dict[int, str] | None = None,
                 conf: float = 0.3, ball_conf: float | None = None,
                 imgsz: int = 640) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("pip install -e '.[vision]' for UltralyticsDetector") from e
        self.model = YOLO(model_path)
        self.conf = conf
        self.ball_conf = conf if ball_conf is None else ball_conf
        self.imgsz = imgsz
        self.class_map = class_map or {
            0: CLASS_BALL, 1: CLASS_GOALKEEPER, 2: CLASS_PLAYER, 3: CLASS_REFEREE,
        }

    def detect(self, frame: np.ndarray) -> list[Detection]:
        floor = min(self.conf, self.ball_conf)
        results = self.model.predict(frame, conf=floor, imgsz=self.imgsz, verbose=False)
        out: list[Detection] = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls.item())
                name = self.class_map.get(cls, str(cls))
                confidence = float(box.conf.item())
                threshold = self.ball_conf if name == CLASS_BALL else self.conf
                if confidence < threshold:
                    continue
                out.append(Detection(
                    xyxy=tuple(box.xyxy[0].tolist()),
                    confidence=confidence,
                    class_name=name,
                    track_id=int(box.id.item()) if box.id is not None else None,
                ))
        return out
