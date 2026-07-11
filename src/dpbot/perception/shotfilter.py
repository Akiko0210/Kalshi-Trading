"""Broadcast shot filter: drop frames that are not the wide tactical shot.

Broadcast feeds cut constantly — replays, close-ups, crowd and studio
shots. The homography is only valid for the calibrated wide framing, so
every other shot type must produce *no* pitch state rather than a wrong
one (a replayed goal chance re-scored as live danger is the worst case).

Three cheap, dependency-free checks:

- **grass ratio** — a wide pitch shot is mostly green; studio/crowd/logo
  shots are not.
- **hard-cut cooldown** — a large jump in the downsampled luma histogram
  marks a cut; hold off a few frames while the new shot settles (and gets
  judged on its own merits).
- **player scale** — in the wide shot players are small; a close-up's
  boxes span a large fraction of the frame height.

This is a guard, not calibration: frames from a *different wide angle*
than the calibrated one can still pass (pitch coords will be off until
per-frame calibration — TVCalib/PnLCalib — lands, plan §5). Recalibrate
with ``dpbot keypoints`` if the main camera framing changes a lot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ShotFilterConfig:
    min_grass_ratio: float = 0.35        # of subsampled pixels that look like pitch
    cut_hist_distance: float = 0.45      # normalized L1 histogram jump = hard cut
    resettle_frames: int = 10            # frames to drop after a detected cut
    max_player_height_frac: float = 0.28 # median bbox height / frame height


class ShotFilter:
    def __init__(self, cfg: ShotFilterConfig | None = None) -> None:
        self.cfg = cfg or ShotFilterConfig()
        self._prev_hist: np.ndarray | None = None
        self._cooldown = 0
        self.drops: dict[str, int] = {}

    def _drop(self, reason: str) -> tuple[bool, str]:
        self.drops[reason] = self.drops.get(reason, 0) + 1
        return False, reason

    def check_frame(self, image: np.ndarray) -> tuple[bool, str]:
        """Pre-detector check: grass ratio + hard-cut cooldown."""
        small = image[::8, ::8]
        if small.ndim == 3:
            b = small[..., 0].astype(np.int16)
            g = small[..., 1].astype(np.int16)
            r = small[..., 2].astype(np.int16)
            grass = (g > r + 10) & (g > b + 10) & (g > 40)
            gray = (b + g + r) // 3
        else:
            grass = np.zeros(small.shape, dtype=bool)
            gray = small.astype(np.int16)

        hist = np.bincount(np.clip(gray, 0, 255).ravel() // 16, minlength=16)
        hist = hist / max(hist.sum(), 1)
        if self._prev_hist is not None:
            distance = float(np.abs(hist - self._prev_hist).sum())
            if distance > self.cfg.cut_hist_distance:
                self._cooldown = self.cfg.resettle_frames
        self._prev_hist = hist

        if self._cooldown > 0:
            self._cooldown -= 1
            return self._drop("cut_cooldown")
        if float(grass.mean()) < self.cfg.min_grass_ratio:
            return self._drop("not_pitch")
        return True, "ok"

    def check_players(
        self, frame_height: int, boxes: list[tuple[float, float, float, float]]
    ) -> tuple[bool, str]:
        """Post-detector check: reject close-ups by player scale."""
        if not boxes or frame_height <= 0:
            return True, "ok"
        heights = sorted((y2 - y1) / frame_height for _, y1, _, y2 in boxes)
        median = heights[len(heights) // 2]
        if median > self.cfg.max_player_height_frac:
            return self._drop("close_up")
        return True, "ok"
