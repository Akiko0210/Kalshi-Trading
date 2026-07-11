"""Team classification (plan §5): attacker vs defender assignment.

v1 is a pure-numpy 2-means over mean torso color — good enough for kits
with contrast, dependency-free, testable. The upgrade path in the plan
(SigLIP embeddings → UMAP → KMeans, robust to lighting and handles GKs)
slots in behind the same ``TeamClassifier`` protocol.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class TeamClassifier(Protocol):
    def fit(self, crops: list[np.ndarray]) -> None: ...
    def predict(self, crops: list[np.ndarray]) -> list[int]: ...


def _mean_torso_color(crop: np.ndarray) -> np.ndarray:
    """Mean color of the upper-middle region (shirt, avoiding grass/legs)."""
    h, w = crop.shape[:2]
    torso = crop[int(0.15 * h):int(0.55 * h), int(0.2 * w):int(0.8 * w)]
    if torso.size == 0:
        torso = crop
    return torso.reshape(-1, crop.shape[-1]).mean(axis=0)


class ColorKMeansTeamClassifier:
    def __init__(self, iters: int = 25, seed: int = 0) -> None:
        self.iters = iters
        self.seed = seed
        self.centers: np.ndarray | None = None

    def fit(self, crops: list[np.ndarray]) -> None:
        feats = np.array([_mean_torso_color(c) for c in crops], dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        centers = feats[rng.choice(len(feats), size=2, replace=False)]
        for _ in range(self.iters):
            dists = np.linalg.norm(feats[:, None, :] - centers[None, :, :], axis=2)
            labels = dists.argmin(axis=1)
            for k in range(2):
                if (labels == k).any():
                    centers[k] = feats[labels == k].mean(axis=0)
        self.centers = centers

    def predict(self, crops: list[np.ndarray]) -> list[int]:
        if self.centers is None:
            raise RuntimeError("call fit() first")
        feats = np.array([_mean_torso_color(c) for c in crops], dtype=np.float64)
        dists = np.linalg.norm(feats[:, None, :] - self.centers[None, :, :], axis=2)
        return dists.argmin(axis=1).tolist()
