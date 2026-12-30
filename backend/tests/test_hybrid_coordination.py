from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.routes.simulations import canonical_runs
from app.coordination.hybrid import HybridConfig, HybridCoordinator
from app.coordination.queen.candidate_scoring import score_candidate
from app.coordination.queen.config import AlgorithmConfig
from app.coordination.queen.drone import DroneState as QueenDroneState
from app.mission.state_manager import CoordinationMode, InvalidMissionTransition
from app.simulation.drone_state import CommunicationLink, DroneRole, DroneStatus
from app.simulation.loader import ScenarioLoader
from app.simulation.dataset_mapping import map_scenario_to_canonical
from app.simulation.hex_engine import HexSimulationEngine


def test_hybrid_weights_are_separate_from_legacy_queen_defaults() -> None:
    assert AlgorithmConfig().battery_weight == 0.45
    config = HybridConfig()
    assert (config.battery_weight, config.distance_weight, config.workload_weight) == (
        0.60,
        0.40,
        0.0,
    )
    candidate = QueenDroneState("D1", 80, (1, 1), 10, pending_workload=10)
    score = score_candidate(
        candidate,
        AlgorithmConfig(
            battery_weight=config.battery_weight,
            distance_weight=config.distance_weight,
            workload_weight=config.workload_weight,
            maximum_reference_distance=20,
        ),
    )
    assert score.total_score == 0.60 * 0.8 + 0.40 * 0.5


def make_hybrid() -> HybridCoordinator:
    scenario = next(
        item for item in ScenarioLoader().load_all()
        if item.scenario_id == "earthquake"
    )
    engine = HexSimulationEngine(
        map_scenario_to_canonical(scenario),
        coordination_mode=CoordinationMode.HYBRID,
    )
    return HybridCoordinator(engine)


def test_hybrid_election_requires_quorum_and_commits_one_queen() -> None:
    coordinator = make_hybrid()
    coordinator.set_partition([{"D1", "D2"}, {"D3", "D4", "D5", "D6"}])
    no_quorum = coordinator.controller_disconnected()
    assert no_quorum["operating_state"] == "DECENTRALIZED_FALLBACK"
    assert no_quorum["quorum"]["established"] is False
    assert no_quorum["queen"]["drone_id"] is None

    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    assert elected["operating_state"] == "HYBRID_QUEEN_ACTIVE"
    assert elected["quorum"]["established"] is True
    assert elected["queen"]["drone_id"] is not None
    assert elected["leadership_epoch"] == 1
    assert sum(
        drone["role"] == DroneRole.QUEEN.value
        for drone in elected["engine"]["drones"].values()
    ) == 1


def test_hybrid_queen_and_workers_move_then_succeed() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    before = elected["engine"]["drones"]
    advanced = coordinator.advance(3)
    after = advanced["engine"]["drones"]
    assert any(
        after[drone_id]["position"] != before[drone_id]["position"]
        for drone_id in before
    )
    assert advanced["engine"]["coverage"]["visited_cells"] > 0
    assert advanced["queen_task"] is None or advanced["queen_task"] in advanced["active_claims"]


def test_queen_failure_succession_preserves_epoch_and_coverage() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    queen_id = elected["queen"]["drone_id"]
    before_coverage = set(elected["engine"]["coverage"]["visited_cell_ids"])
    result = coordinator.recover([queen_id])
    assert result["operating_state"] == "HYBRID_QUEEN_ACTIVE"
    assert result["queen"]["drone_id"] != queen_id
    assert result["leadership_epoch"] == 2
    assert before_coverage.issubset(result["engine"]["coverage"]["visited_cell_ids"])
    assert result["succession_events"]


def test_repeated_queen_failures_never_reappoint_unavailable_drones() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    failed = []
    for _ in range(3):
        queen_id = elected["queen"]["drone_id"]
        failed.append(queen_id)
        elected = coordinator.recover([queen_id])
        assert elected["operating_state"] == "HYBRID_QUEEN_ACTIVE"
        assert elected["queen"]["drone_id"] not in failed
        assert elected["engine"]["drones"][elected["queen"]["drone_id"]]["status"] not in {
            "failed",
            "returning",
            "parked",
            "stalled",
        }


def test_queen_communication_failure_elects_replacement_and_releases_work() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    queen_id = elected["queen"]["drone_id"]
    drone = coordinator.engine._drones[queen_id]
    drone.communication_link = CommunicationLink.NONE
    coordinator.engine.state_manager.update_drone(queen_id, drone)

    result = coordinator.advance(1)

    assert result["operating_state"] == "HYBRID_QUEEN_ACTIVE"
    assert result["queen"]["drone_id"] != queen_id
    assert result["leadership_epoch"] == 2
    assert result["engine"]["drones"][queen_id]["status"] == DroneStatus.FAILED.value
    assert all(
        task["status"] == "completed" or task["assigned_to"] != queen_id
        for task in result["engine"]["tasks"].values()
    )
    coordinator.allocate()
    assert coordinator.snapshot()["queen"]["drone_id"] != queen_id


def test_healthy_queen_heartbeat_prevents_false_succession() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    queen_id = elected["queen"]["drone_id"]

    result = coordinator.advance(coordinator.config.heartbeat_timeout + 1)

    assert result["queen"]["drone_id"] == queen_id
    assert result["leadership_epoch"] == 1
    assert result["engine"]["drones"][queen_id]["last_heartbeat"] == result["engine"]["tick"]


def test_low_battery_queen_returns_and_succession_preserves_return_state() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    queen_id = elected["queen"]["drone_id"]
    queen = coordinator.engine._drones[queen_id]
    queen.position = (12, 12)
    coordinator.engine.state_manager.update_drone(queen_id, queen)
    queen.battery_percentage = 24.9
    queen.soc = 0.249
    active_task = next(
        (
            task_id
            for task_id, task in coordinator.engine.get_state()["tasks"].items()
            if task["assigned_to"] == queen_id
        ),
        None,
    )
    if active_task is None:
        active_task = next(
            task_id
            for task_id, task in coordinator.engine.get_state()["tasks"].items()
            if task["status"] == "pending"
        )
        coordinator.engine.assign_task(active_task, queen_id)

    result = coordinator.advance(1)

    assert result["operating_state"] == "HYBRID_QUEEN_ACTIVE"
    assert result["queen"]["drone_id"] != queen_id
    assert result["leadership_epoch"] == 2
    assert result["engine"]["drones"][queen_id]["status"] == DroneStatus.RETURNING.value
    assert result["engine"]["tasks"][active_task]["status"] == "pending"
    assert all(
        task["assigned_to"] != queen_id
        for task in result["engine"]["tasks"].values()
    )
    after_return_tick = coordinator.advance(1)
    assert after_return_tick["engine"]["drones"][queen_id]["status"] in {
        DroneStatus.RETURNING.value,
        DroneStatus.PARKED.value,
    }
    assert after_return_tick["queen"]["drone_id"] != queen_id


def test_no_eligible_replacement_enters_explicit_fallback() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    queen_id = elected["queen"]["drone_id"]
    for drone_id in sorted(elected["engine"]["drones"]):
        if drone_id != queen_id:
            coordinator.engine.mark_drone_unavailable(
                drone_id,
                reason="succession test",
            )

    result = coordinator.recover([queen_id])

    assert result["operating_state"] == "DECENTRALIZED_FALLBACK"
    assert result["queen"]["drone_id"] is None
    assert result["leadership_epoch"] == 2
    assert result["election_result"]["status"] == "no-quorum"


def test_controller_recovery_reconciles_before_centralized_authority() -> None:
    coordinator = make_hybrid()
    elected = coordinator.controller_disconnected()
    first_queen = elected["queen"]["drone_id"]
    after_first_failure = coordinator.recover([first_queen])
    second_queen = after_first_failure["queen"]["drone_id"]
    coordinator.recover([second_queen])
    coordinator.advance(2)
    before = coordinator.engine.get_state()
    active_before = {
        task_id
        for task_id, task in before["tasks"].items()
        if task["status"] == "assigned"
    }
    assert active_before
    completed_before = {
        task_id
        for task_id, task in before["tasks"].items()
        if task["status"] == "completed"
    }
    coverage_before = set(before["coverage"]["visited_cell_ids"])

    recovered = coordinator.controller_reconnected()

    assert recovered["operating_state"] == "CENTRALIZED"
    assert recovered["controller_connected"] is True
    assert recovered["reconciliation_status"] == "completed"
    assert recovered["engine"]["coordination_mode"] == CoordinationMode.CENTRALIZED.value
    assert recovered["queen"]["drone_id"] is None
    assert completed_before.issubset(
        {
            task_id
            for task_id, task in recovered["engine"]["tasks"].items()
            if task["status"] == "completed"
        }
    )
    assert coverage_before.issubset(
        recovered["engine"]["coverage"]["visited_cell_ids"]
    )
    owners = [
        task["assigned_to"]
        for task in recovered["engine"]["tasks"].values()
        if task["status"] == "assigned"
    ]
    assert owners
    assert len(owners) == len(set(owners))
    assert all(
        recovered["engine"]["tasks"][task_id]["status"] in {"pending", "assigned"}
        for task_id in active_before
    )
    assert all(
        drone["role"] != DroneRole.QUEEN.value
        for drone in recovered["engine"]["drones"].values()
    )


def test_hybrid_api_mode_is_not_centralized_fallback() -> None:
    from app.main import app

    response = TestClient(app).post(
        "/api/simulations/canonical",
        json={"scenario_id": "earthquake", "mode": "hybrid"},
    )
    assert response.status_code == 201
    state = response.json()
    assert state["mode"] == "hybrid"
    assert state["operating_state"] == "CENTRALIZED"
    assert canonical_runs.get(state["engine"]["run_id"]).__class__ is HybridCoordinator
