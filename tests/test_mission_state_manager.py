import pytest

from app.mission.state_manager import (
    CoordinationMode,
    InvalidMissionTransition,
    MissionStateManager,
    MissionStatus,
)
from app.simulation.drone_state import CommunicationLink, DroneState
from app.simulation.grid import LAUNCHPAD, SEARCHABLE_CELL_IDS


def make_manager(**kwargs):
    return MissionStateManager(
        "mission-1",
        mission_cell_ids=SEARCHABLE_CELL_IDS[:3],
        **kwargs,
    )


def make_drone(drone_id="D1", position=LAUNCHPAD):
    return DroneState(
        drone_id=drone_id,
        position=position,
        communication_link=CommunicationLink.MESH,
    )


def test_mission_creation_and_legal_lifecycle():
    manager = make_manager(coordination_mode=CoordinationMode.HYBRID)
    assert manager.status is MissionStatus.CREATED
    manager.change_status(MissionStatus.READY)
    manager.change_status("running")
    manager.change_status(MissionStatus.PAUSED)
    manager.change_status(MissionStatus.RUNNING)
    manager.change_status(MissionStatus.COMPLETED)
    assert manager.snapshot()["coordination_mode"] == "hybrid"


def test_invalid_lifecycle_transition_is_rejected():
    manager = make_manager()
    with pytest.raises(InvalidMissionTransition):
        manager.change_status(MissionStatus.RUNNING)
    manager.change_status(MissionStatus.READY)
    manager.change_status(MissionStatus.RUNNING)
    manager.change_status(MissionStatus.COMPLETED)
    with pytest.raises(InvalidMissionTransition):
        manager.change_status(MissionStatus.RUNNING)


def test_drone_registration_updates_and_duplicates():
    manager = make_manager()
    manager.register_drone(make_drone())
    with pytest.raises(ValueError):
        manager.register_drone(make_drone())
    manager.update_drone("D1", make_drone(position=(13, 34)))
    assert manager.snapshot()["drones"]["D1"]["position"] == [13, 34]
    with pytest.raises(KeyError):
        manager.update_drone("D9", make_drone("D9"))


def test_zone_registration_assignment_and_completion():
    manager = make_manager()
    manager.register_drone(make_drone())
    manager.register_zone("A", SEARCHABLE_CELL_IDS[:2])
    with pytest.raises(ValueError):
        manager.register_zone("A", SEARCHABLE_CELL_IDS[:1])
    manager.assign_zone("A", "D1")
    manager.mark_zone_complete("A")
    zone = manager.snapshot()["zones"]["A"]
    assert zone["assigned_drone_ids"] == ["D1"]
    assert zone["completed"] is True
    with pytest.raises(KeyError):
        manager.mark_zone_complete("Z")


def test_tick_and_epoch_are_monotonic():
    manager = make_manager()
    manager.record_tick(3)
    with pytest.raises(ValueError):
        manager.record_tick(2)
    manager.register_drone(make_drone())
    manager.update_queen("D1", 2)
    with pytest.raises(ValueError):
        manager.update_queen("D1", 1)


def test_network_failure_coverage_and_snapshot_are_defensive():
    manager = make_manager(event_history_limit=2)
    manager.register_drone(make_drone())
    manager.update_network_state(
        controller_available=False,
        partition_groups={"g1": ["D1"]},
    )
    manager.update_coverage(SEARCHABLE_CELL_IDS[:2])
    manager.record_failure("drone_unresponsive", drone_id="D1", details={"reason": "timeout"})
    snapshot = manager.snapshot()
    snapshot["drones"]["D1"]["position"][0] = 999
    snapshot["network"]["partition_groups"]["g1"].append("D9")
    snapshot["events"].clear()
    fresh = manager.snapshot()
    assert fresh["drones"]["D1"]["position"] == list(LAUNCHPAD)
    assert fresh["network"]["partition_groups"]["g1"] == ["D1"]
    assert len(fresh["events"]) == 2
    assert fresh["coverage"]["percentage"] == pytest.approx(66.67, abs=0.01)
    assert fresh["failures"][0]["type"] == "drone_unresponsive"


def test_validation_rejects_unknown_positions_and_network_members():
    manager = make_manager()
    with pytest.raises(ValueError):
        manager.register_drone(make_drone(position=(25, 0)))
    manager.register_drone(make_drone())
    with pytest.raises(KeyError):
        manager.update_network_state(controller_available=True, partition_groups={"g": ["D9"]})


def test_event_history_is_bounded_and_tick_is_engine_owned():
    manager = make_manager(event_history_limit=3)
    manager.register_drone(make_drone())
    manager.record_tick(5)
    manager.update_controller_state(False)
    events = manager.snapshot()["events"]
    assert len(events) == 3
    assert manager.tick == 5
    with pytest.raises(ValueError):
        manager.record_tick(4)
