from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from app.coordination.hybrid import HybridCoordinator
from app.main import app
from app.mission.state_manager import CoordinationMode
from app.simulation.dataset_mapping import map_scenario_to_canonical
from app.simulation.drone_state import DroneStatus
from app.simulation.hex_engine import HexSimulationEngine
from app.simulation.loader import DroneDefinition, ScenarioDefinition, ScenarioLoader, TaskDefinition
from app.algorithms.battery_capacity import CAP_WH


def metrics_scenario(*, drones=((12, 34),), tasks=()) -> ScenarioDefinition:
    return ScenarioDefinition(
        scenario_id="metrics-test",
        name="Metrics test",
        disaster_type="test",
        seed=1,
        width=25,
        height=35,
        grid=(),
        blocked_cells=frozenset(),
        restricted_cells=frozenset(),
        tasks=tuple(tasks),
        drones=tuple(
            DroneDefinition(f"D{index + 1}", "scout", col, row, "idle")
            for index, (col, row) in enumerate(drones)
        ),
        candidate_detections=(),
    )


def test_movement_distance_energy_and_task_metrics_use_engine_state() -> None:
    engine = HexSimulationEngine(metrics_scenario())
    engine.request_move("D1", (12, 32))
    state = engine.advance(2)
    metrics = state["performance_metrics"]

    assert metrics["mission"]["elapsed_ticks"] == 2
    assert metrics["mission"]["coverage_percentage"] == state["coverage"]["percentage"]
    assert metrics["mission"]["total_searchable_cells"] == state["coverage"]["mission_cells"]
    assert metrics["drone"]["total_movement_steps"] == 2
    assert metrics["drone"]["total_distance_travelled_hex"] == 2
    expected_energy = (
        100.0 - state["drones"]["D1"]["battery_percentage"]
    ) * CAP_WH / 100.0
    assert abs(metrics["drone"]["total_estimated_energy_consumed_wh"] - expected_energy) < 1e-6
    assert metrics["mission"]["remaining_uncovered_cells"] == (
        metrics["mission"]["total_searchable_cells"] - metrics["mission"]["covered_cells"]
    )


def test_task_reassignment_and_duplicate_ownership_metrics() -> None:
    task = TaskDefinition("T1", "search", 12, 30, 1, 1, 60)
    engine = HexSimulationEngine(
        metrics_scenario(drones=((12, 34), (11, 34)), tasks=(task,))
    )
    engine.assign_task("T1", "D1")
    engine.release_assignment("T1", reason="metrics-test")
    engine.assign_task("T1", "D2")

    metrics = engine.get_state()["performance_metrics"]
    assert metrics["mission"]["active_assignments"] == 1
    assert metrics["mission"]["pending_tasks"] == 0
    assert metrics["coordination"]["task_reassignment_count"] == 1
    assert metrics["coordination"]["duplicate_active_task_ownership_count"] == 0


def test_landing_metrics_use_recorded_landing_state() -> None:
    engine = HexSimulationEngine(metrics_scenario(drones=((12, 33),)))
    drone = engine._drones["D1"]
    engine._drones["D1"] = replace(
        drone,
        battery_percentage=30.0,
        soc=0.30,
    )
    engine.state_manager.update_drone("D1", engine._drones["D1"])
    engine._prepare_low_battery_return("D1")
    state = engine.advance(1)
    metrics = state["performance_metrics"]

    assert state["drones"]["D1"]["status"] == DroneStatus.PARKED.value
    assert metrics["landing"]["successful_landings"] == 1
    assert metrics["landing"]["occupied_landing_slots"] == 1
    assert metrics["landing"]["average_battery_at_landing_percentage"] == 30.0
    assert metrics["landing"]["failed_landing_attempts"] == 0


def test_canonical_api_returns_identical_metrics_schema_for_all_modes() -> None:
    client = TestClient(app)
    schemas = []
    for mode in ("centralized", "decentralized", "hybrid"):
        response = client.post(
            "/api/simulations/canonical",
            json={"scenario_id": "earthquake", "mode": mode},
        )
        assert response.status_code == 201
        metrics = response.json()["engine"]["performance_metrics"]
        schemas.append(
            {
                group: tuple(fields)
                for group, fields in metrics.items()
            }
        )
        assert metrics["mission"]["elapsed_ticks"] == 0
        assert metrics["mission"]["coverage_percentage"] == 0.0
        assert metrics["drone"]["total_movement_steps"] == 0
        assert metrics["drone"]["total_estimated_energy_consumed_wh"] == 0.0
    assert schemas[0] == schemas[1] == schemas[2]


def test_hybrid_event_metrics_count_recorded_election_succession_and_recovery() -> None:
    scenario = next(
        item for item in ScenarioLoader().load_all()
        if item.scenario_id == "earthquake"
    )
    engine = HexSimulationEngine(
        map_scenario_to_canonical(scenario),
        coordination_mode=CoordinationMode.HYBRID,
    )
    coordinator = HybridCoordinator(engine)
    elected = coordinator.controller_disconnected()
    coordinator.recover([elected["queen"]["drone_id"]])
    state = coordinator.controller_reconnected()["engine"]
    metrics = state["performance_metrics"]

    assert metrics["coordination"]["controller_communication_failures"] == 1
    assert metrics["coordination"]["queen_elections"] == 2
    assert metrics["coordination"]["queen_succession_count"] == 1
    assert metrics["coordination"]["successful_controller_recoveries"] == 1
    assert metrics["coordination"]["coordination_mode_transitions"] == 2


def test_failed_landing_attempt_is_counted_from_recorded_failure() -> None:
    engine = HexSimulationEngine(
        metrics_scenario(drones=((12, 32),), tasks=()),
    )
    engine._landing_slots = ()
    drone = engine._drones["D1"]
    engine._drones["D1"] = replace(
        drone,
        battery_percentage=30.0,
        soc=0.30,
    )
    engine.state_manager.update_drone("D1", engine._drones["D1"])

    engine._prepare_low_battery_return("D1")

    metrics = engine.get_state()["performance_metrics"]
    assert metrics["landing"]["failed_landing_attempts"] == 1
    assert metrics["drone"]["total_movement_steps"] == 0
