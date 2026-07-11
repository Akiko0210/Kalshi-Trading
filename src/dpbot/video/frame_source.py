"""Source-agnostic ``FrameSource`` (plan Phase 0).

Every frame carries both a video-clock timestamp and the wall-clock time
it became available — the pair that lets the latency estimator measure
``video_lag`` and the recorder replay sessions faithfully. A capture card
off a low-latency feed is just another source (plan §3: cutting video_lag
is the highest-leverage infra investment).
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    video_ts: float          # seconds on the video clock
    wall_ts: float           # unix seconds when the frame became available
    image: np.ndarray | None


class FrameSource(ABC):
    @abstractmethod
    def frames(self) -> Iterator[Frame]: ...

    def close(self) -> None:
        pass


class OpenCVSource(FrameSource):
    """File, RTSP/HTTP stream, or capture-card device index via OpenCV.

    ``realtime=True`` paces file playback at the native FPS so offline
    runs exercise the same timing paths as live capture.
    """

    def __init__(self, source: str | int, realtime: bool = False) -> None:
        try:
            import cv2
        except ImportError as e:
            raise ImportError("pip install -e '.[vision]' for OpenCVSource") from e
        self._cv2 = cv2
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise IOError(f"cannot open video source {source!r}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.realtime = realtime

    def frames(self) -> Iterator[Frame]:
        index = 0
        started = time.time()
        while True:
            ok, image = self.cap.read()
            if not ok:
                return
            video_ts = self.cap.get(self._cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not video_ts:
                video_ts = index / self.fps
            if self.realtime:
                lead = started + video_ts - time.time()
                if lead > 0:
                    time.sleep(lead)
            yield Frame(index=index, video_ts=video_ts, wall_ts=time.time(), image=image)
            index += 1

    def close(self) -> None:
        self.cap.release()


class FFmpegScreenSource(FrameSource):
    """macOS screen capture via ffmpeg/avfoundation — point dpbot at the
    browser or player window showing the match, no capture card needed.

    The frame clock is wall time (it's live by definition), so video_ts
    counts seconds since capture start. Frames are scaled to a fixed
    ``width×height`` so the raw pipe has a known frame size.

    Requires Screen Recording permission for your terminal app
    (System Settings → Privacy & Security → Screen Recording); without it
    ffmpeg fails or produces black frames.
    """

    def __init__(self, screen_index: int = 0, fps: float = 10.0,
                 width: int = 1280, height: int = 720,
                 first_frame_timeout_s: float = 10.0) -> None:
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise IOError("ffmpeg not found on PATH (brew install ffmpeg)")
        self.width, self.height, self.fps = width, height, fps
        self.first_frame_timeout_s = first_frame_timeout_s
        self._frame_bytes = width * height * 3
        self.proc = subprocess.Popen(
            [ffmpeg, "-loglevel", "error",
             "-f", "avfoundation", "-framerate", str(fps),
             "-capture_cursor", "0", "-i", f"Capture screen {screen_index}",
             "-vf", f"scale={width}:{height}",
             "-pix_fmt", "bgr24", "-f", "rawvideo", "-r", str(fps), "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def _read_exact(self, deadline: float | None = None) -> bytes | None:
        """Read one frame; None on EOF or (first frame only) deadline."""
        import select

        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        chunks, need = [], self._frame_bytes
        while need > 0:
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                ready, _, _ = select.select([fd], [], [], remaining)
                if not ready:
                    return None
            chunk = os.read(fd, need)
            if not chunk:
                return None
            chunks.append(chunk)
            need -= len(chunk)
        return b"".join(chunks)

    def frames(self) -> Iterator[Frame]:
        index = 0
        started = time.time()
        while True:
            deadline = started + self.first_frame_timeout_s if index == 0 else None
            buf = self._read_exact(deadline)
            if buf is None:
                if index == 0:
                    self.close()
                    err = b""
                    if self.proc.stderr is not None:
                        err = self.proc.stderr.read() or b""
                    raise IOError(
                        "screen capture produced no frames within "
                        f"{self.first_frame_timeout_s:.0f}s — likely missing Screen "
                        "Recording permission for your terminal app (System Settings "
                        "→ Privacy & Security → Screen Recording), which needs a "
                        "restart of the terminal after granting. "
                        f"ffmpeg said: {err.decode(errors='replace').strip() or '(nothing)'}"
                    )
                return
            image = np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
            now = time.time()
            yield Frame(index=index, video_ts=now - started, wall_ts=now, image=image)
            index += 1

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class SyntheticSource(FrameSource):
    """Fixed-rate empty frames for tests and dry runs."""

    def __init__(self, n_frames: int, fps: float = 25.0, start_wall_ts: float = 0.0) -> None:
        self.n_frames = n_frames
        self.fps = fps
        self.start_wall_ts = start_wall_ts

    def frames(self) -> Iterator[Frame]:
        for i in range(self.n_frames):
            ts = i / self.fps
            yield Frame(index=i, video_ts=ts, wall_ts=self.start_wall_ts + ts, image=None)
