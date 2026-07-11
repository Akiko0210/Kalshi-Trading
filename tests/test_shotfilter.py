"""ShotFilter: broadcast cuts, non-pitch shots, and close-ups produce no state."""

from __future__ import annotations

import numpy as np

from dpbot.perception.shotfilter import ShotFilter, ShotFilterConfig


def pitch_frame(h: int = 360, w: int = 640) -> np.ndarray:
    """Mostly-green BGR frame — a wide pitch shot."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 1] = 120                      # green
    img[..., 0] = 40
    img[..., 2] = 40
    img[: h // 5] = 180                    # a strip of stadium/crowd at the top
    return img


def studio_frame(h: int = 360, w: int = 640) -> np.ndarray:
    """No grass at all — studio / crowd / graphics."""
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    img[..., 2] = 160                      # reddish
    return img


def test_pitch_shot_passes_and_studio_drops():
    f = ShotFilter()
    ok, _ = f.check_frame(pitch_frame())
    assert ok
    ok, reason = f.check_frame(studio_frame())
    # first non-pitch frame is both a cut and not-pitch; either reason is a drop
    assert not ok and reason in ("not_pitch", "cut_cooldown")
    assert sum(f.drops.values()) == 1


def test_hard_cut_triggers_cooldown_then_recovers():
    cfg = ShotFilterConfig(resettle_frames=3)
    f = ShotFilter(cfg)
    assert f.check_frame(pitch_frame())[0]
    f.check_frame(studio_frame())          # hard cut
    # back on the pitch shot: first frames still in cooldown…
    results = [f.check_frame(pitch_frame()) for _ in range(4)]
    assert not results[0][0]
    # …but it recovers within the resettle window
    assert results[-1][0]


def test_stable_pitch_stream_never_drops():
    f = ShotFilter()
    frames = [pitch_frame() for _ in range(10)]
    assert all(f.check_frame(img)[0] for img in frames)
    assert f.drops == {}


def test_close_up_rejected_by_player_scale():
    f = ShotFilter()
    # wide shot: players ~8% of frame height
    small = [(0, 100, 20, 130) for _ in range(6)]
    assert f.check_players(360, small)[0]
    # close-up: players ~60% of frame height
    big = [(0, 50, 200, 270) for _ in range(4)]
    ok, reason = f.check_players(360, big)
    assert not ok and reason == "close_up"


def test_no_players_is_not_a_scale_violation():
    f = ShotFilter()
    assert f.check_players(360, [])[0]
