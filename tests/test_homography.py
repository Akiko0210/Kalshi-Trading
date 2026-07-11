import numpy as np

from dpbot.perception.homography import (
    PITCH_KEYPOINTS,
    ViewTransformer,
    find_homography,
)

H_TRUE = np.array([
    [1.2, 0.1, 5.0],
    [0.05, 0.9, -3.0],
    [5e-4, 2e-4, 1.0],
])


def _project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    homo = np.column_stack([pts, np.ones(len(pts))])
    mapped = (h @ homo.T).T
    return mapped[:, :2] / mapped[:, 2:3]


def test_recovers_known_homography():
    src = np.array(list(PITCH_KEYPOINTS.values())[:6])
    dst = _project(H_TRUE, src)
    h = find_homography(src, dst)
    assert np.allclose(h, H_TRUE / H_TRUE[2, 2], atol=1e-8)


def test_view_transformer_round_trip():
    pitch = np.array(list(PITCH_KEYPOINTS.values()))
    image = _project(H_TRUE, pitch)
    transformer = ViewTransformer(image, pitch)   # image -> pitch meters
    recovered = transformer.transform_points(image)
    assert np.allclose(recovered, pitch, atol=1e-6)


def test_needs_four_points():
    import pytest

    with pytest.raises(ValueError):
        find_homography(np.zeros((3, 2)), np.zeros((3, 2)))


def test_empty_input():
    pitch = np.array(list(PITCH_KEYPOINTS.values())[:4])
    image = _project(H_TRUE, pitch)
    transformer = ViewTransformer(image, pitch)
    out = transformer.transform_points(np.zeros((0, 2)))
    assert out.shape == (0, 2)
