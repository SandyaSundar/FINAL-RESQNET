from __future__ import annotations

import pytest

from app.mission.state_manager import (
    CoordinationMode,
    InvalidMissionTransition,
    MissionStateManager,
)
from app.simulation.drone_state import (
    CommunicationLink,
    DroneRole,
    DroneState,
    DroneStatus,
)


def manager() -> MissionStateManager:
    state = MissionStateManager("contract-test", coordination_mode=CoordinationMode.HYBRID)
    state.register_drone(
        DroneState(
            "D1",
            communication_link=CommunicationLink.OPERATOR,
        )
    )
    return state


def test_coordination_recovery_transitions_are_validated_and_recorded() -> None:
    state = manager()
    state.set_coordination_mode(CoordinationMode.CENTRALIZED_RECOVERY)
    state.set_coordination_mode(CoordinationMode.CENTRALIZED)
    assert state.snapshot()["coordination_mode"] == "centralized"
    transitions = [
        event for event in state.snapshot()["events"]
        if event["type"] == "coordination_mode_changed"
    ]
    assert len(transitions) == 2


def test_coordination_rejects_invalid_transitions() -> None:
    state = manager()
    with pytest.raises(InvalidMissionTransition):
        state.set_coordination_mode(CoordinationMode.CENTRALIZED)
    state.set_coordination_mode(CoordinationMode.CENTRALIZED_RECOVERY)
    with pytest.raises(InvalidMissionTransition):
        state.set_coordination_mode(CoordinationMode.HYBRID)


def test_role_updates_validate_unknown_drone_stale_epoch_and_queen_commit() -> None:
    state = manager()
    with pytest.raises(KeyError):
        state.update_drone_role("unknown", DroneRole.WORKER, 0)
    with pytest.raises(ValueError):
        state.update_drone_role("D1", DroneRole.QUEEN, 1)

    state.update_queen("D1", 1)
    state.update_drone_role("D1", DroneRole.QUEEN, 1)
    with pytest.raises(ValueError):
        state.update_drone_role("D1", DroneRole.WORKER, 0)
    state.update_drone_role("D1", DroneRole.WORKER, 2)
    assert state.snapshot()["drones"]["D1"]["role"] == "worker"


def test_returning_drone_cannot_be_committed_as_queen() -> None:
    state = manager()
    state.update_queen("D1", 1)
    drone = state._drones["D1"]
    drone.status = DroneStatus.RETURNING
    state.update_drone("D1", drone)

    with pytest.raises(ValueError, match="unavailable"):
        state.update_drone_role("D1", DroneRole.QUEEN, 1)


def test_repeated_same_role_update_is_safe() -> None:
    state = manager()
    state.update_queen("D1", 1)
    state.update_drone_role("D1", DroneRole.QUEEN, 1)
    state.update_drone_role("D1", DroneRole.QUEEN, 1)
    assert state.snapshot()["drones"]["D1"]["queen_leadership_epoch"] == 1
