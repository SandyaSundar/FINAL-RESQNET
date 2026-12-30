"""Heartbeat-driven repeated Queen succession."""

from .drone import DroneState
from .queen_election import ElectionResult, QueenElection


class QueenSuccession:
    def __init__(self, election: QueenElection) -> None:
        self.election = election

    def detect_failure(self, queen: DroneState, current_step: int) -> bool:
        return (
            not queen.operational
            or not queen.flight_controller_healthy
            or not queen.can_communicate
            or current_step - queen.last_heartbeat >= self.election.config.heartbeat_timeout
        )

    def succeed(
        self, drones: list[DroneState], current_step: int, election_id: str | None = None
    ) -> ElectionResult:
        if self.election.state.controller_connected:
            return ElectionResult(
                "none",
                self.election.state.queen_id,
                self.election.state.leadership_epoch,
                [],
                "controller-connected",
            )
        queen_id = self.election.state.queen_id
        queen = next((drone for drone in drones if drone.drone_id == queen_id), None)
        if queen is not None and not self.detect_failure(queen, current_step):
            return ElectionResult("none", queen_id, self.election.state.leadership_epoch, [], "queen-healthy")
        if queen_id:
            self.election.state.failed_queens.add(queen_id)
        self.election.state.clear_queen()
        for drone in drones:
            drone.is_queen = False
        return self.election.elect(
            drones,
            election_id=election_id or f"succession-{self.election.state.leadership_epoch + 1}",
            current_step=current_step,
        )
