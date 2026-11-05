from __future__ import annotations

from dataclasses import dataclass, field

from .config import DecentralizedConfig
from .peer_state import LocalPeerView
from .task_negotiation import ClaimProposal
from .task_selection import select_task


@dataclass
class DroneAgent:
    drone_id: str
    config: DecentralizedConfig
    view: LocalPeerView
    sequence: int = 0
    claim_epoch: int = 0
    completed_tasks: set[str] = field(default_factory=set)

    def next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def propose_claim(self, tick: int, state: dict[str, object]) -> ClaimProposal | None:
        drone = state["drones"][self.drone_id]
        if drone["status"] in {"failed", "disconnected", "returning", "parked", "stalled"}:
            return None
        if not drone["operational"] or drone["assigned_work_ids"]:
            return None
        utility = select_task(
            tuple(drone["position"]),
            float(drone["battery_percentage"]),
            self.view.known_tasks,
            self.config,
        )
        if utility is None:
            return None
        self.claim_epoch += 1
        return ClaimProposal(utility.task_id, self.drone_id, self.claim_epoch, tick)
