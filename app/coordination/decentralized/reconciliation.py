from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReconciliationEvent:
    tick: int
    task_id: str
    winner_id: str | None
    loser_ids: tuple[str, ...]
    reason: str

