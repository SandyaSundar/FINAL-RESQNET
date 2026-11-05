from app.coordination.centralized import (
    AssignmentStatus,
    CentralizedCoordinator,
)
from app.simulation.hex_engine import HexSimulationEngine
from app.simulation.drone_state import DroneStatus
from app.simulation.loader import ScenarioDefinition, TaskDefinition, DroneDefinition


def make_scenario(tasks=(), drones=((12, 34), (13, 34)), statuses=()):
    return ScenarioDefinition(
        scenario_id="centralized-test",
        name="Centralized test",
        disaster_type="test",
        seed=3,
        width=25,
        height=35,
        grid=(),
        blocked_cells=frozenset(),
        restricted_cells=frozenset(),
        tasks=tuple(tasks),
        drones=tuple(
            DroneDefinition(
                f"D{index + 1}",
                "scout",
                col,
                row,
                statuses[index] if index < len(statuses) else "idle",
            )
            for index, (col, row) in enumerate(drones)
        ),
        candidate_detections=(),
    )


def task(task_id, position):
    return TaskDefinition(task_id, "search", position[0], position[1], 1, 1, 30)


def test_centralized_allocation_issues_independent_hex_goals():
    engine = HexSimulationEngine(
        make_scenario(tasks=(task("T1", (12, 30)), task("T2", (13, 30))))
    )
    coordinator = CentralizedCoordinator(engine)
    state = coordinator.allocate()
    assignments = state["assignments"]
    assigned = [
        item for item in assignments.values()
        if item["status"] == AssignmentStatus.ASSIGNED.value
    ]
    assert len(assigned) == 2
    assert len({item["drone_id"] for item in assigned}) == 2

    advanced = coordinator.advance(5)
    assert 1 <= advanced["engine"]["tick"] <= 5
    assert advanced["engine"]["coverage"]["visited_cells"] >= 1


def test_no_eligible_drone_is_reported_without_invalid_movement():
    engine = HexSimulationEngine(
        make_scenario(
            tasks=(task("T1", (12, 30)),),
            drones=((12, 34),),
            statuses=("disconnected",),
        )
    )
    coordinator = CentralizedCoordinator(engine)
    result = coordinator.allocate()
    assert result["assignments"]["T1"]["status"] == AssignmentStatus.UNASSIGNED.value


def test_deferred_and_unreachable_work_are_explicit():
    engine = HexSimulationEngine(
        make_scenario(tasks=(task("T1", (0, 0)),), drones=((12, 34),))
    )
    coordinator = CentralizedCoordinator(engine)
    result = coordinator.allocate()
    assert result["assignments"]["T1"]["status"] == AssignmentStatus.DEFERRED.value


def test_api_canonical_path_is_additive():
    from fastapi.testclient import TestClient
    from app.main import app

    response = TestClient(app).post(
        "/api/simulations/canonical",
        json={"scenario_id": "earthquake", "mode": "centralized"},
    )
    assert response.status_code == 201
    run_id = response.json()["engine"]["run_id"]
    tick = TestClient(app).post(
        f"/api/simulations/canonical/{run_id}/ticks",
        json={"ticks": 1},
    )
    assert tick.status_code == 200
    assert tick.json()["engine"]["tick"] == 1


def test_failure_recovery_reassigns_unfinished_work_and_preserves_coverage():
    engine = HexSimulationEngine(
        make_scenario(
            tasks=(task("T1", (12, 30)),),
            drones=((12, 34), (13, 34)),
        )
    )
    coordinator = CentralizedCoordinator(engine)
    coordinator.allocate()
    engine.mark_drone_unavailable("D1", reason="flight controller failure")

    recovered = coordinator.recover()

    assert recovered["assignments"]["T1"]["drone_id"] == "D2"
    assert recovered["assignments"]["T1"]["status"] == AssignmentStatus.ASSIGNED.value
    assert recovered["engine"]["tasks"]["T1"]["assigned_to"] == "D2"
    assert recovered["engine"]["drones"]["D1"]["status"] == DroneStatus.FAILED.value
    assert any(
        event["type"] == "failure_recorded"
        for event in recovered["engine"]["events"]
    )


def test_recovery_with_no_replacement_keeps_work_unassigned():
    engine = HexSimulationEngine(
        make_scenario(tasks=(task("T1", (12, 30)),), drones=((12, 34),))
    )
    coordinator = CentralizedCoordinator(engine)
    coordinator.allocate()
    engine.mark_drone_unavailable("D1", reason="lost link")

    result = coordinator.recover()

    assert result["assignments"]["T1"]["status"] == AssignmentStatus.UNASSIGNED.value
    assert result["engine"]["tasks"]["T1"]["assigned_to"] is None
    assert result["engine"]["tasks"]["T1"]["status"] == "pending"


def test_engine_contracts_reject_completed_and_unknown_work():
    engine = HexSimulationEngine(
        make_scenario(tasks=(task("T1", (12, 30)),))
    )
    engine.assign_task("T1", "D1")
    engine.request_move("D1", (12, 30))
    engine.advance(10)

    import pytest

    with pytest.raises(KeyError):
        engine.assign_task("missing", "D1")
    with pytest.raises(KeyError):
        engine.release_assignment("missing", reason="test")
    with pytest.raises(ValueError):
        engine.release_assignment("T1", reason="completed")


def test_api_exposes_additive_canonical_recovery():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    created = client.post(
        "/api/simulations/canonical",
        json={"scenario_id": "earthquake", "mode": "centralized"},
    )
    assert created.status_code == 201
    run_id = created.json()["engine"]["run_id"]
    drone_id = next(iter(created.json()["engine"]["drones"]))

    response = client.post(
        f"/api/simulations/canonical/{run_id}/recover",
        json={"drone_ids": [drone_id]},
    )

    assert response.status_code == 200
    assert response.json()["engine"]["drones"][drone_id]["status"] == "failed"
