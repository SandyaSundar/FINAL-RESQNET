"""Epoch-based, duplicate-resistant election protocol."""

from dataclasses import dataclass
from .config import AlgorithmConfig
from .drone import DroneState
from .queen_state import QueenState
from .queen_selection import select_queen


@dataclass(frozen=True)
class ElectionResult:
    election_id: str
    queen_id: str | None
    epoch: int
    candidate_scores: list
    status: str


class QueenElection:
    def __init__(self, config: AlgorithmConfig, state: QueenState | None = None) -> None:
        self.config = config
        self.state = state or QueenState()
        self._completed_elections: set[str] = set()

    def controller_disconnected(self) -> None:
        self.state.controller_connected = False
        self.state.hybrid_mode = True

    def elect(
        self,
        drones: list[DroneState],
        voters: set[str] | None = None,
        election_id: str = "controller-loss",
        current_step: int | None = None,
    ) -> ElectionResult:
        if current_step is not None and current_step < 0:
            raise ValueError("current_step must be non-negative")
        if self.state.controller_connected:
            return ElectionResult(
                election_id, self.state.queen_id, self.state.leadership_epoch, [], "controller-connected"
            )
        if election_id in self._completed_elections:
            return ElectionResult(election_id, self.state.queen_id, self.state.leadership_epoch, [], "duplicate-ignored")
        if not self.state.begin_election(election_id):
            return ElectionResult(election_id, self.state.queen_id, self.state.leadership_epoch, [], "already-in-progress")
        current_queen = next(
            (drone for drone in drones if drone.drone_id == self.state.queen_id),
            None,
        )
        if current_queen is not None and current_queen.available:
            self.state.election_in_progress = False
            self.state.election_id = None
            return ElectionResult(
                election_id, current_queen.drone_id, self.state.leadership_epoch, [], "queen-healthy"
            )
        excluded = self.state.failed_queens
        winner, ranked = select_queen(drones, self.config, excluded)
        if winner is None:
            self.state.clear_queen()
            self.state.election_in_progress = False
            self.state.election_id = None
            return ElectionResult(election_id, None, self.state.leadership_epoch, ranked, "no-eligible-candidate")
        voter_set = voters if voters is not None else {
            drone.drone_id for drone in drones if drone.can_communicate
        }
        self.state.appoint(winner.drone_id, voter_set)
        for drone in drones:
            drone.is_queen = drone.drone_id == winner.drone_id
        if current_step is not None:
            winner_drone = next(drone for drone in drones if drone.drone_id == winner.drone_id)
            winner_drone.last_heartbeat = current_step
        self._completed_elections.add(election_id)
        return ElectionResult(election_id, winner.drone_id, self.state.leadership_epoch, ranked, "elected")
