"""Timestamped session recorder (plan Phase 0): everything the offline
loop needs — market events and signals — as one JSONL stream.

Event schema (one JSON object per line, all with float ``ts``):
  {"ts", "type": "quote",         "ticker", "bid", "ask"}
  {"ts", "type": "trade",         "ticker", "price", "count", "taker_side"}
  {"ts", "type": "book_snapshot", "ticker", "yes": [[p,s]..], "no": [[p,s]..]}
  {"ts", "type": "book_delta",    "ticker", "side", "price", "delta"}
  {"ts", "type": "signal",        "signal_id", "video_ts", "danger_score",
                                   "attacking_team", "ticker", "p_offside",
                                   "offside_confidence"}
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class SessionRecorder:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def write(self, event: dict[str, Any], ts: float | None = None) -> None:
        event.setdefault("ts", ts if ts is not None else time.time())
        self._fh.write(json.dumps(event) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "SessionRecorder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_events(path: str | Path) -> list[dict[str, Any]]:
    events = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    events.sort(key=lambda e: e["ts"])
    return events
