"""Per-signal logging of every term in the EV equation (plan §0):

    EV ≈ P_goal · P_fill(TARGET_JUMP) · TARGET_JUMP − P_fizzle · (drift + fees + spread)

Every skip, entry, and exit is one JSONL record so the real numbers come
from real matches, not assumptions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EvLogger:
    def __init__(self, path: str | Path | None = None) -> None:
        self.records: list[dict[str, Any]] = []
        self._fh = open(path, "a", encoding="utf-8") if path else None

    def log(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        if self._fh:
            self._fh.write(json.dumps(record, default=str) + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a session's records into the EV terms."""
    skips = [r for r in records if r.get("event") == "skip"]
    entries = [r for r in records if r.get("event") == "entry"]
    exits = [r for r in records if r.get("event") == "exit"]

    tp_fills = [r for r in exits if r.get("outcome") == "tp_fill"]
    partial_tps = [r for r in exits if r.get("outcome") == "partial_tp"]
    fizzles = [r for r in exits if r.get("outcome") in ("fizzle", "halt")]
    pnl = sum(r.get("pnl_cents", 0) for r in exits)
    fees = sum(r.get("fees_cents", 0) for r in exits)

    skip_reasons: dict[str, int] = {}
    for r in skips:
        for reason in r.get("reasons", []):
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    n_exit = len(exits)
    return {
        "signals_seen": len(skips) + len(entries),
        "entries": len(entries),
        "exits": n_exit,
        "tp_fills": len(tp_fills),
        "partial_tp_fills": len(partial_tps),
        "fizzles": len(fizzles),
        "p_fill": (len(tp_fills) / n_exit) if n_exit else None,
        "net_pnl_cents": pnl,
        "fees_cents": fees,
        "avg_win_cents": (sum(r["pnl_cents"] for r in tp_fills) / len(tp_fills)) if tp_fills else None,
        "avg_loss_cents": (sum(r["pnl_cents"] for r in fizzles) / len(fizzles)) if fizzles else None,
        "skip_reasons": skip_reasons,
    }
