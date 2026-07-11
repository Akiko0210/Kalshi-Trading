"""Glue from per-frame pitch states to DangerSignal lifecycles (plan §4).

``SignalEmitter`` owns signal identity: one dangerous possession keeps one
``signal_id`` while its score stays alive, so the engine can watch the
same possession fizzle. It emits continuously above a floor — thresholds
for *acting* live in the engine (StrategyConfig), not here.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from dpbot.models import DangerSignal
from dpbot.perception.danger import DangerModel, PitchState, PlattCalibrator


@dataclass(frozen=True)
class EmitterConfig:
    emit_floor: float = 0.20     # start/keep emitting above this
    reset_floor: float = 0.12    # possession considered over below this
    cooldown_s: float = 8.0      # re-crossing within cooldown resumes the same id


class SignalEmitter:
    def __init__(self, ticker_by_team: dict[str, str], cfg: EmitterConfig | None = None) -> None:
        self.cfg = cfg or EmitterConfig()
        self.ticker_by_team = ticker_by_team
        self._active_id: str | None = None
        self._active_team: str | None = None
        self._last_id: str | None = None
        self._last_team: str | None = None
        self._deactivated_at: float | None = None

    def update(
        self,
        state: PitchState,
        calibrated_score: float,
        now: float,
        p_offside: float | None = None,
        offside_confidence: float = 0.0,
    ) -> DangerSignal | None:
        team = state.attacking_team
        if calibrated_score < self.cfg.reset_floor:
            if self._active_id is not None:
                self._last_id = self._active_id
                self._last_team = self._active_team
                self._deactivated_at = now
                self._active_id = None
            return None

        if self._active_id is None:
            if calibrated_score < self.cfg.emit_floor:
                return None
            resumable = (
                self._last_id is not None
                and self._deactivated_at is not None
                and now - self._deactivated_at < self.cfg.cooldown_s
                and team == self._last_team
            )
            self._active_id = self._last_id if resumable else f"sig-{uuid.uuid4().hex[:12]}"
            self._active_team = team
        elif team != self._active_team:
            # Possession flipped: that's a different trade thesis, new id.
            self._active_id = f"sig-{uuid.uuid4().hex[:12]}"
            self._active_team = team
        ticker = self.ticker_by_team.get(team)
        if ticker is None:
            return None
        return DangerSignal(
            signal_id=self._active_id,
            ts=now,
            video_ts=state.video_ts,
            danger_score=calibrated_score,
            attacking_team=team,
            ticker=ticker,
            p_offside=p_offside,
            offside_confidence=offside_confidence,
        )


class PerceptionPipeline:
    """PitchState stream → calibrated score → DangerSignal stream.

    Building PitchState from raw frames (detector + team classifier +
    homography) happens upstream; this keeps the scoring/emission path
    testable without vision dependencies.
    """

    def __init__(
        self,
        model: DangerModel,
        calibrator: PlattCalibrator | None,
        emitter: SignalEmitter,
    ) -> None:
        self.model = model
        self.calibrator = calibrator
        self.emitter = emitter
        self._prev_state: PitchState | None = None

    def process_state(self, state: PitchState, now: float) -> DangerSignal | None:
        raw = self.model.score_state(state, self._prev_state)
        self._prev_state = state
        score = self.calibrator.transform(raw) if self.calibrator else raw
        return self.emitter.update(state, score, now)
