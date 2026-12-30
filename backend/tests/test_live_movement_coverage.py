from app.coordination.centralized import CentralizedCoordinator
from app.simulation.dataset_mapping import map_scenario_to_canonical
from app.simulation.grid import SEARCHABLE_CELLS, cell_id
from app.simulation.hex_engine import HexSimulationEngine
from app.simulation.loader import ScenarioLoader


def canonical_scenario(scenario_id: str):
    scenario = next(
        scenario
        for scenario in ScenarioLoader().load_all()
        if scenario.scenario_id == scenario_id
    )
    return map_scenario_to_canonical(scenario)


def test_canonical_search_tasks_cover_all_traversable_search_cells():
    scenario = canonical_scenario("earthquake")
    engine = HexSimulationEngine(scenario)
    state = engine.get_state()
    blocked = set(state["grid"]["blocked_cell_ids"])
    restricted = set(state["grid"]["restricted_cell_ids"])
    expected_cells = SEARCHABLE_CELLS.difference(blocked, restricted)

    assert set(state["coverage"]["visited_cell_ids"]) == set()
    assert state["coverage"]["mission_cells"] == len(expected_cells)
    assert len(state["tasks"]) == len(expected_cells)
    assert state["grid"]["operational_base"] == [3, 7]
    assert {
        tuple(drone["home_position"])
        for drone in state["drones"].values()
    } == {(3, 7)}


def test_centralized_search_reallocates_after_each_completed_goal():
    engine = HexSimulationEngine(canonical_scenario("earthquake"))
    coordinator = CentralizedCoordinator(engine)

    initial = engine.get_state()
    coordinator.allocate()
    final = coordinator.advance(20)["engine"]

    assert final["coverage"]["visited_cells"] > initial["coverage"]["visited_cells"]
    assert final["coverage"]["percentage"] > 0
    for task in final["tasks"].values():
        if task["status"] == "completed":
            assert all(
                task["task_id"] not in drone["assigned_work_ids"]
                for drone in final["drones"].values()
            )
    for drone in final["drones"].values():
        assert cell_id(*drone["position"]) in SEARCHABLE_CELLS
