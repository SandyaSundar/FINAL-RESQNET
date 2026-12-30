from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimProposal:
    task_id: str
    drone_id: str
    claim_epoch: int
    tick: int


def resolve_claims(
    proposals: list[ClaimProposal],
    *,
    task_capacity: dict[str, int],
) -> tuple[dict[str, list[ClaimProposal]], list[ClaimProposal]]:
    winners: dict[str, list[ClaimProposal]] = {}
    losers: list[ClaimProposal] = []
    for task_id in sorted(task_capacity):
        ordered = sorted(
            (proposal for proposal in proposals if proposal.task_id == task_id),
            key=lambda item: (item.claim_epoch, item.tick, item.drone_id),
        )
        winners[task_id] = ordered[:task_capacity[task_id]]
        losers.extend(ordered[task_capacity[task_id]:])
    return winners, losers
