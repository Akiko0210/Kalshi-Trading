import numpy as np

from dpbot.perception.danger import DangerModel, PitchState
from dpbot.perception.pipeline import EmitterConfig, PerceptionPipeline, SignalEmitter

TICKERS = {"CRO": "K-CRO", "POR": "K-POR"}


def state(team="CRO", ts=0.0):
    return PitchState(ts=ts, video_ts=ts, ball_xy=(90.0, 34.0), attacking_team=team,
                      attack_direction=1, attackers=np.zeros((0, 2)),
                      defenders=np.zeros((0, 2)))


def test_signal_lifecycle_and_id_stability():
    em = SignalEmitter(TICKERS, EmitterConfig(emit_floor=0.2, reset_floor=0.12,
                                              cooldown_s=8.0))
    assert em.update(state(ts=0), 0.1, now=0) is None
    first = em.update(state(ts=1), 0.5, now=1)
    assert first is not None and first.ticker == "K-CRO"
    # hysteresis: between reset and emit floor stays alive with the same id
    dipped = em.update(state(ts=2), 0.15, now=2)
    assert dipped.signal_id == first.signal_id
    # below reset floor: possession over
    assert em.update(state(ts=3), 0.05, now=3) is None
    # re-crossing within cooldown resumes the same possession id
    resumed = em.update(state(ts=4), 0.5, now=4)
    assert resumed.signal_id == first.signal_id
    assert em.update(state(ts=5), 0.05, now=5) is None
    # after the cooldown it's a new possession
    fresh = em.update(state(ts=20), 0.5, now=20)
    assert fresh.signal_id != first.signal_id


def test_possession_flip_gets_new_id_and_ticker():
    em = SignalEmitter(TICKERS)
    cro = em.update(state("CRO", ts=1), 0.5, now=1)
    por = em.update(state("POR", ts=2), 0.5, now=2)
    assert por.signal_id != cro.signal_id
    assert por.ticker == "K-POR"


def test_unmapped_team_emits_nothing():
    em = SignalEmitter({"CRO": "K-CRO"})
    assert em.update(state("BRA", ts=1), 0.9, now=1) is None


def test_pipeline_scores_and_emits():
    pipeline = PerceptionPipeline(DangerModel(), None, SignalEmitter(TICKERS))
    dangerous = PitchState(
        ts=1.0, video_ts=1.0, ball_xy=(95.0, 34.0), attacking_team="CRO",
        attack_direction=1, possessor_xy=(95.0, 34.0),
        attackers=np.array([[95.0, 34.0], [90.0, 30.0]]),
        defenders=np.array([[88.0, 30.0], [89.0, 38.0], [102.0, 34.0]]),
    )
    quiet = PitchState(
        ts=2.0, video_ts=2.0, ball_xy=(30.0, 20.0), attacking_team="CRO",
        attack_direction=1, possessor_xy=(30.0, 20.0),
        attackers=np.array([[30.0, 20.0]]),
        defenders=np.array([[60.0, 30.0], [65.0, 38.0], [102.0, 34.0]]),
    )
    sig = pipeline.process_state(dangerous, now=1.0)
    assert sig is not None and sig.danger_score > 0.6
    assert pipeline.process_state(quiet, now=2.0) is None
