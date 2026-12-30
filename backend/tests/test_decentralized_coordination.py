from __future__ import annotations

from fastapi.testclient import TestClient

from app.coordination.decentralized import DecentralizedConfig, DecentralizedCoordinator
from app.coordination.decentralized.message_protocol import MessageType, PeerMessage
from app.coordination.decentralized.task_negotiation import ClaimProposal, resolve_claims
from app.mission.state_manager import CoordinationMode
from app.simulation.drone_state import DroneStatus
from app.simulation.hex_engine import HexSimulationEngine, UnreachablePath
from app.simulation.loader import DroneDefinition, ScenarioDefinition, TaskDefinition


def make_scenario() -> ScenarioDefinition:
    return ScenarioDefinition(
        scenario_id="decentralized-test",
        name="Decentralized test",
        disaster_type="test",
        seed=4,
        width=25,
        height=35,
        grid=(),
        blocked_cells=frozenset(),
        restricted_cells=frozenset(),
        tasks=(
            TaskDefinition("T1", "search", 12, 30, 1, 1, 30),
            TaskDefinition("T2", "search", 13, 30, 1, 1, 30),
        ),
        drones=(
            DroneDefinition("D1", "scout", 12, 34, "idle"),
            DroneDefinition("D2", "scout", 13, 34, "idle"),
        ),
        candidate_detections=(),
    )


def make_manager() -> DecentralizedCoordinator:
    engine = HexSimulationEngine(
        make_scenario(),
        coordination_mode=CoordinationMode.DECENTRALIZED,
    )
    return DecentralizedCoordinator(engine)


def test_message_protocol_rejects_invalid_ordering_and_accepts_broadcast() -> None:
    message = PeerMessage(
        MessageType.HEARTBEAT,
        "D1",
        None,
        "mission",
        1,
        0,
        {},
    )
    assert message.message_id
    try:
        PeerMessage(MessageType.HEARTBEAT, "D1", "D2", "mission", 0, 0, {})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid sequence was accepted")


def test_claim_resolution_is_deterministic() -> None:
    winners, losers = resolve_claims(
        [
            ClaimProposal("T1", "D2", 1, 1),
            ClaimProposal("T1", "D1", 1, 1),
        ],
        task_capacity={"T1": 1},
    )
    assert winners["T1"][0].drone_id == "D1"
    assert [proposal.drone_id for proposal in losers] == ["D2"]


def test_independent_agents_allocate_through_engine_and_move() -> None:
    manager = make_manager()
    initial = manager.allocate()
    assigned = initial["active_claims"]
    assert len(assigned) == 2
    assert initial["peer_connectivity"]["D1"] == ["D2"]

    advanced = manager.advance(3)
    assert advanced["engine"]["tick"] == 3
    assert any(
        drone["position"] != drone["home_position"]
        for drone in advanced["engine"]["drones"].values()
    )
    assert advanced["current_drone_tasks"]["D1"]


def test_partition_and_reconnection_are_visible_without_bypassing_engine() -> None:
    manager = make_manager()
    manager.set_partition([{"D1"}, {"D2"}])
    partitioned = manager.allocate()
    assert partitioned["network_partitions"] == [["D1"], ["D2"]]
    assert partitioned["peer_connectivity"]["D1"] == []

    reconnected = manager.set_partition([])
    assert reconnected["network_partitions"] == []
    assert reconnected["peer_connectivity"]["D1"] == ["D2"]
    assert reconnected["reconciliation_events"]


def test_failure_releases_work_and_reassigns_to_another_agent() -> None:
    manager = make_manager()
    created = manager.allocate()
    failed_drone = next(iter(created["active_claims"].values()))
    recovered = manager.recover([failed_drone])
    assert recovered["engine"]["drones"][failed_drone]["status"] == DroneStatus.FAILED.value
    assert set(recovered["active_claims"].values()) <= {"D1", "D2"} - {failed_drone}


def test_failed_move_releases_claim_for_future_allocation(monkeypatch) -> None:
    manager = make_manager()

    def reject_move(drone_id: str, destination: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        raise UnreachablePath("temporary occupied route")

    monkeypatch.setattr(manager.engine, "request_move", reject_move)
    result = manager.allocate()

    assert result["active_claims"] == {}
    assert all(
        task["assigned_to"] is None
        for task in result["engine"]["tasks"].values()
    )


def test_canonical_api_selects_decentralized_mode() -> None:
    from app.main import app

    response = TestClient(app).post(
        "/api/simulations/canonical",
        json={"scenario_id": "earthquake", "mode": "decentralized"},
    )
    assert response.status_code == 201
    state = response.json()
    assert state["mode"] == "decentralized"
    assert "peer_connectivity" in state
    assert state["engine"]["coordination_mode"] == "decentralized"
