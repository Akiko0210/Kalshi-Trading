"""Image → pitch-plane homography (plan §5: camera calibration).

A normalized-DLT ``ViewTransformer`` maps image points (player feet, ball)
to pitch coordinates in meters. Correspondences come from pitch-keypoint
detection — Roboflow's keypoint model to start, upgradable to
sportlight/TVCalib/PnLCalib without touching anything downstream.
"""

from __future__ import annotations

import numpy as np

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# Pitch model coordinates (meters), origin at the left goal line's bottom
# corner, x toward the right goal, y across the pitch.
#
# box_*_bottom/top are the box's outer edge (18-yard line); goal_*_bottom/top
# are where that same box meets the goal line — together the four corners of
# one penalty box, which is usually the only complete rectangle visible in a
# tight broadcast shot (pitch corners and the halfway line rarely are).
PITCH_KEYPOINTS: dict[str, tuple[float, float]] = {
    "corner_bl": (0.0, 0.0),
    "corner_tl": (0.0, PITCH_WIDTH_M),
    "corner_br": (PITCH_LENGTH_M, 0.0),
    "corner_tr": (PITCH_LENGTH_M, PITCH_WIDTH_M),
    "center": (PITCH_LENGTH_M / 2, PITCH_WIDTH_M / 2),
    "center_bottom": (PITCH_LENGTH_M / 2, 0.0),
    "center_top": (PITCH_LENGTH_M / 2, PITCH_WIDTH_M),
    "penalty_spot_left": (11.0, PITCH_WIDTH_M / 2),
    "penalty_spot_right": (PITCH_LENGTH_M - 11.0, PITCH_WIDTH_M / 2),
    "box_left_bottom": (16.5, PITCH_WIDTH_M / 2 - 20.16),
    "box_left_top": (16.5, PITCH_WIDTH_M / 2 + 20.16),
    "box_right_bottom": (PITCH_LENGTH_M - 16.5, PITCH_WIDTH_M / 2 - 20.16),
    "box_right_top": (PITCH_LENGTH_M - 16.5, PITCH_WIDTH_M / 2 + 20.16),
    "goal_left_bottom": (0.0, PITCH_WIDTH_M / 2 - 20.16),
    "goal_left_top": (0.0, PITCH_WIDTH_M / 2 + 20.16),
    "goal_right_bottom": (PITCH_LENGTH_M, PITCH_WIDTH_M / 2 - 20.16),
    "goal_right_top": (PITCH_LENGTH_M, PITCH_WIDTH_M / 2 + 20.16),
}


def _normalization(points: np.ndarray) -> np.ndarray:
    """Hartley normalization: translate to centroid, scale to mean dist √2."""
    centroid = points.mean(axis=0)
    dists = np.linalg.norm(points - centroid, axis=1)
    scale = np.sqrt(2) / max(dists.mean(), 1e-12)
    return np.array([
        [scale, 0, -scale * centroid[0]],
        [0, scale, -scale * centroid[1]],
        [0, 0, 1],
    ])


def find_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalized DLT from ≥4 point correspondences. Returns 3×3 H with
    ``dst ~ H @ src`` in homogeneous coordinates."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 4 or src.shape != dst.shape:
        raise ValueError("need >= 4 matching source/target points")

    t_src = _normalization(src)
    t_dst = _normalization(dst)
    src_h = (t_src @ np.column_stack([src, np.ones(len(src))]).T).T
    dst_h = (t_dst @ np.column_stack([dst, np.ones(len(dst))]).T).T

    rows = []
    for (x, y, _), (u, v, _) in zip(src_h, dst_h):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h_norm = vt[-1].reshape(3, 3)

    h = np.linalg.inv(t_dst) @ h_norm @ t_src
    return h / h[2, 2]


class ViewTransformer:
    def __init__(self, source_points: np.ndarray, target_points: np.ndarray) -> None:
        self.h = find_homography(source_points, target_points)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        if pts.size == 0:
            return pts.reshape(0, 2)
        homo = np.column_stack([pts, np.ones(len(pts))])
        mapped = (self.h @ homo.T).T
        return mapped[:, :2] / mapped[:, 2:3]
