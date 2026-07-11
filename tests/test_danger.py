import numpy as np

from dpbot.perception.danger import (
    DangerModel,
    PitchState,
    PlattCalibrator,
    danger_features,
    reliability_table,
)

MODEL = DangerModel()


def make_state(ball, attackers, defenders, possessor=None, direction=1, ts=0.0):
    return PitchState(
        ts=ts, video_ts=ts, ball_xy=ball, attacking_team="CRO",
        attack_direction=direction,
        attackers=np.array(attackers, dtype=float),
        defenders=np.array(defenders, dtype=float),
        possessor_xy=possessor,
    )


DANGEROUS = make_state(
    ball=(95.0, 34.0), possessor=(95.0, 34.0),
    attackers=[[95, 34], [90, 30]],
    defenders=[[88, 30], [89, 38], [102, 34]],   # line beaten, only GK deep
)

MIDFIELD = make_state(
    ball=(52.0, 34.0), possessor=(52.0, 34.0),
    attackers=[[52, 34], [48, 20]],
    defenders=[[60, 30], [65, 38], [102, 34]],
)


def test_dangerous_scores_higher_than_midfield():
    assert MODEL.score_state(DANGEROUS) > 0.6
    assert MODEL.score_state(MIDFIELD) < 0.1


def test_attack_direction_flip_is_symmetric():
    def mirror(p):
        return (105.0 - p[0], p[1])

    mirrored = make_state(
        ball=mirror(DANGEROUS.ball_xy), possessor=mirror(DANGEROUS.possessor_xy),
        attackers=[mirror(p) for p in DANGEROUS.attackers],
        defenders=[mirror(p) for p in DANGEROUS.defenders],
        direction=-1,
    )
    assert abs(MODEL.score_state(mirrored) - MODEL.score_state(DANGEROUS)) < 1e-9


def test_goalward_ball_movement_raises_score():
    prev = make_state(ball=(80.0, 34.0), attackers=[[80, 34]],
                      defenders=[[88, 30], [89, 38]], ts=0.0)
    still = make_state(ball=(90.0, 34.0), attackers=[[90, 34]],
                       defenders=[[88, 30], [89, 38]], ts=1.0)
    feats_moving = danger_features(still, prev)
    feats_static = danger_features(still, None)
    assert feats_moving[5] > 0
    assert feats_static[5] == 0
    assert MODEL.raw_score(feats_moving) > MODEL.raw_score(feats_static)


def test_platt_calibrator_recovers_sigmoid():
    rng = np.random.default_rng(7)
    raw = rng.uniform(0, 1, size=8000)
    true_p = 1 / (1 + np.exp(-(4 * raw - 2)))
    outcomes = rng.uniform(size=raw.size) < true_p
    cal = PlattCalibrator().fit(raw, outcomes)
    for s in (0.2, 0.5, 0.8):
        expected = 1 / (1 + np.exp(-(4 * s - 2)))
        assert abs(cal.transform(s) - expected) < 0.05


def test_reliability_table_bins():
    scores = np.array([0.05, 0.15, 0.55, 0.65, 0.95])
    outcomes = np.array([0, 0, 1, 0, 1])
    rows = reliability_table(scores, outcomes, bins=10)
    assert sum(r["n"] for r in rows) == 5
    assert all(0 <= r["observed_rate"] <= 1 for r in rows)
