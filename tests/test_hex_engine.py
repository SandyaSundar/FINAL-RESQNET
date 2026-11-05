from dataclasses import replace

import pytest

from app.simulation.drone_state import CommunicationLink, DroneState, DroneStatus
from app.simulation.grid import LAUNCHPAD, SEARCHABLE_CELL_IDS, cell_id, neighbours
from app.simulation.hex_engine import HexEngineError, HexSimulationEngine, UnreachablePath
from app.simulation.loader import ScenarioDefinition, TaskDefinition, DroneDefinition


def scenario(
    *,
    drones=((12, 34),),
    tasks=(),
    blocked=(),
    restricted=(),
):
    return ScenarioDefinition(
        scenario_id="hex-test",
        name="Hex test",
        disaster_type="test",
        seed=1,
        width=25,
        height=35,
        grid=(),
        blocked_cells=frozenset(blocked),
        restricted_cells=frozenset(restricted),
        tasks=tuple(tasks),
        drones=tuple(
            DroneDefinition(f"D{index + 1}", "scout", col, row, "idle")
            for index, (col, row) in enumerate(drones)
        ),
        candidate_detections=(),
    )


def task(task_id, col, row):
    return TaskDefinition(task_id, "search", col, row, 1, 1, 60)


def test_initializes_canonical_grid_drones_zones_and_manager():
    engine = HexSimulationEngine(
        scenario(tasks=(task("T1", 12, 30),)),
        mission_id="m1",
    )
    state = engine.get_state()
    assert state["grid"]["columns"] == 25
    assert state["grid"]["rows"] == 35
    assert len(state["grid"]["searchable_cell_ids"]) == 505
    assert state["drones"]["D1"]["position"] == list(LAUNCHPAD)
    assert state["zones"]["T1"]["cell_ids"] == [cell_id(12, 30)]
    assert state["status"] == "ready"


def test_neighbours_and_pathfinding_use_hex_geometry():
    engine = HexSimulationEngine(scenario())
    start = (12, 34)
    destination = neighbours(*start)[0]
    assert engine.find_path(start, destination) == (start, destination)
    path = engine.find_path(start, (10, 32))
    assert all(b in neighbours(*a) for a, b in zip(path, path[1:]))
    assert engine.find_path(start, start) == (start,)


def test_obstacles_and_restricted_cells_are_not_enterable():
    blocked = neighbours(*LAUNCHPAD)[0]
    engine = HexSimulationEngine(scenario(blocked=(blocked,)))
    assert cell_id(*blocked) in engine.blocked_cells
    assert blocked not in engine.neighbours(LAUNCHPAD)
    with pytest.raises(HexEngineError):
        engine.find_path(LAUNCHPAD, blocked)


def test_unreachable_destination_and_invalid_endpoints():
    destination = (12, 32)
    walls = tuple(neighbours(*destination))
    walls = tuple(position for position in walls if position != LAUNCHPAD)
    engine = HexSimulationEngine(scenario(blocked=walls))
    with pytest.raises(UnreachablePath):
        engine.find_path(LAUNCHPAD, destination)
    with pytest.raises(HexEngineError):
        engine.find_path((25, 34), LAUNCHPAD)


def test_deterministic_occupancy_conflict_resolution():
    first = neighbours(*LAUNCHPAD)[0]
    target = neighbours(*first)[0]
    engine = HexSimulationEngine(scenario(drones=(LAUNCHPAD, first)))
    engine.request_move("D1", target)
    engine.request_move("D2", target)
    engine.advance()
    positions = {tuple(state["position"]) for state in engine.get_state()["drones"].values()}
    assert len(positions) == 2
    assert engine.get_state()["drones"]["D1"]["position"] != list(target)


def test_movement_updates_coverage_and_tick():
    destination = (12, 30)
    engine = HexSimulationEngine(scenario())
    engine.request_move("D1", destination)
    state = engine.advance(10)
    assert state["tick"] <= 10
    assert state["drones"]["D1"]["position"] == list(destination)
    assert cell_id(*destination) in state["coverage"]["visited_cell_ids"]


def test_task_completion_and_mission_lifecycle():
    destination = (12, 30)
    engine = HexSimulationEngine(scenario(tasks=(task("T1", *destination),)))
    engine.request_move("D1", destination)
    state = engine.advance(10)
    assert state["tasks"]["T1"]["status"] == "completed"
    assert state["zones"]["T1"]["completed"] is True
    assert state["status"] == "completed"


def test_disabled_drone_cannot_move_and_network_state_is_synchronized():
    engine = HexSimulationEngine(scenario())
    disabled = replace(engine._drones["D1"], status=DroneStatus.DISCONNECTED, communication_link=CommunicationLink.NONE)
    engine._drones["D1"] = disabled
    with pytest.raises(HexEngineError):
        engine.request_move("D1", neighbours(*LAUNCHPAD)[0])
    engine.update_controller_state(False, {"isolated": ["D1"]})
    state = engine.get_state()
    assert state["network"]["controller_available"] is False
    assert state["network"]["partition_groups"] == {"isolated": ["D1"]}


def test_low_battery_drone_returns_to_operational_landing_slot_and_parks():
    engine = HexSimulationEngine(
        scenario(drones=((12, 33),))
    )
    drone = engine._drones["D1"]
    drone.battery_percentage = 30.0
    drone.soc = 0.30

    engine._prepare_low_battery_return("D1")
    state = engine.advance(1)

    assert state["drones"]["D1"]["status"] == DroneStatus.PARKED.value
    assert tuple(state["drones"]["D1"]["landing_location"]) in engine.landing_slots
    assert state["drones"]["D1"]["battery_at_landing"] == 30.0
    assert state["landing"]["occupancy"]["D1"] == state["drones"]["D1"]["landing_location"]


def test_landing_slots_prevent_simultaneous_occupancy():
    engine = HexSimulationEngine(
        scenario(drones=((12, 34), (11, 34)))
    )
    for drone in engine._drones.values():
        drone.battery_percentage = 30.0
        drone.soc = 0.30

    engine._prepare_low_battery_return("D1")
    engine._prepare_low_battery_return("D2")

    state = engine.get_state()
    locations = [
        tuple(drone["landing_location"])
        for drone in state["drones"].values()
        if drone["landing_location"] is not None
    ]
    assert len(locations) == len(set(locations))


def test_no_landing_slot_stalls_drone_without_search_reassignment():
    base = LAUNCHPAD
    blocked = (base, *neighbours(*base))
    engine = HexSimulationEngine(
        scenario(drones=((12, 32),), blocked=blocked)
    )
    drone = engine._drones["D1"]
    drone.battery_percentage = 30.0
    drone.soc = 0.30

    engine._prepare_low_battery_return("D1")

    state = engine.get_state()
    assert state["drones"]["D1"]["status"] == DroneStatus.STALLED.value
    assert state["landing"]["occupancy"] == {}
    assert state["events"][-1]["type"] == "failure_recorded"
