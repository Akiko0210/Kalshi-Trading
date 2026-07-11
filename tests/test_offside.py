import numpy as np

from dpbot.perception.danger import PitchState
from dpbot.perception.offside import offside_read


def kick_moment(ball=(80.0, 34.0)):
    return PitchState(
        ts=0.0, video_ts=0.0, ball_xy=ball, attacking_team="CRO",
        attack_direction=1,
        attackers=np.array([[82.0, 30.0]]),
        defenders=np.array([[86.0, 20.0], [88.0, 30.0], [102.0, 34.0]]),
    )


def test_beyond_the_line_reads_offside():
    read = offside_read(kick_moment(), receiver_xy=(92.0, 30.0))
    assert read.margin_m == 4.0            # second-last defender at x=88
    assert read.p_offside > 0.95
    assert read.confidence == 1.0


def test_behind_the_line_reads_onside():
    read = offside_read(kick_moment(), receiver_xy=(84.0, 30.0))
    assert read.margin_m == -4.0
    assert read.p_offside < 0.05


def test_tight_call_has_low_confidence():
    read = offside_read(kick_moment(), receiver_xy=(88.3, 30.0))
    assert 0.3 < read.p_offside < 0.7
    assert read.confidence < 0.2


def test_cannot_be_offside_behind_ball():
    # receiver level with the defenders but behind the ball played from deeper
    read = offside_read(kick_moment(ball=(90.0, 34.0)), receiver_xy=(89.0, 30.0))
    assert read.margin_m < 0


def test_own_half_is_never_offside():
    state = PitchState(
        ts=0.0, video_ts=0.0, ball_xy=(30.0, 34.0), attacking_team="CRO",
        attack_direction=1,
        attackers=np.array([[35.0, 30.0]]),
        defenders=np.array([[40.0, 20.0], [45.0, 30.0]]),
    )
    read = offside_read(state, receiver_xy=(48.0, 30.0))
    assert read.margin_m < 0               # line clamps to halfway at 52.5
