"""Phase 2 shadow mode: run the already-priced gate on live signals and
log verdicts — **no orders of any kind**.

This measures the plan's real go/no-go number (§8 Phase 2 exit): how often
a dangerous possession finds the market still stale ("stale-entry
opportunity") vs already reacted, given your actual video lag. Positive
EV is impossible if this rate is ~zero, no matter how good the vision is.
"""

from __future__ import annotations

from dpbot.evlog import EvLogger
from dpbot.gate import GateConfig, GateVerdict, evaluate_gate
from dpbot.market.history import MarketHistory
from dpbot.models import DangerSignal


class ShadowGate:
    def __init__(
        self,
        gate_cfg: GateConfig,
        histories: dict[str, MarketHistory],
        evlog: EvLogger,
        entry_threshold: float,
    ) -> None:
        self.gate_cfg = gate_cfg
        self.histories = histories
        self.evlog = evlog
        self.entry_threshold = entry_threshold
        self._signals_seen: set[str] = set()
        self._signals_allowed: set[str] = set()
        self._evals = 0
        self._allowed_evals = 0
        self._reason_counts: dict[str, int] = {}

    def on_signal(self, sig: DangerSignal, now: float) -> GateVerdict | None:
        """Evaluate the gate exactly as the engine would at entry time."""
        history = self.histories.get(sig.ticker)
        if history is None or sig.danger_score < self.entry_threshold:
            return None

        first = sig.signal_id not in self._signals_seen
        self._signals_seen.add(sig.signal_id)
        verdict = evaluate_gate(history, now, self.gate_cfg)
        self._evals += 1
        if verdict.allowed:
            self._allowed_evals += 1
            self._signals_allowed.add(sig.signal_id)
        for reason in verdict.reasons:
            self._reason_counts[reason] = self._reason_counts.get(reason, 0) + 1

        self.evlog.log({
            "event": "shadow", "ts": now, "ticker": sig.ticker,
            "signal_id": sig.signal_id, "first_eval": first,
            "danger_score": sig.danger_score, "video_ts": sig.video_ts,
            "allowed": verdict.allowed, "reasons": list(verdict.reasons),
            "gate": verdict.metrics,
        })
        return verdict

    def summary(self) -> dict:
        n_signals = len(self._signals_seen)
        n_allowed = len(self._signals_allowed)
        return {
            "signals": n_signals,
            "signals_with_stale_entry": n_allowed,
            # The Phase 2 exit metric: fraction of dangerous possessions
            # where a stale entry was available at least once.
            "opportunity_rate": (n_allowed / n_signals) if n_signals else None,
            "gate_evals": self._evals,
            "allowed_evals": self._allowed_evals,
            "skip_reasons": dict(sorted(self._reason_counts.items())),
        }
