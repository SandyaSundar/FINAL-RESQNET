from app.coordination.centralized import CentralizedCoordinator
from app.simulation.dataset_mapping import (
    MAPPING_CONFIGS,
    mapped_base_position,
    map_scenario_to_canonical,
)
from app.simulation.grid import LAUNCHPAD, SEARCHABLE_CELLS, cell_id, is_valid_coordinate
from app.simulation.hex_engine import HexSimulationEngine
from app.simulation.loader import ScenarioLoader


def test_mapping_is_deterministic_and_preserves_entity_relationships():
    scenarios = ScenarioLoader().load_all()
    for scenario in scenarios:
        first = map_scenario_to_canonical(scenario)
        second = map_scenario_to_canonical(scenario)
        assert first == second
        assert (first.width, first.height) == (25, 35)
        assert first.blocked_cells.isdisjoint(first.restricted_cells)


def test_mapped_entities_are_searchable_valid_and_collision_free():
    for scenario in ScenarioLoader().load_all():
        mapped = map_scenario_to_canonical(scenario)
        drones = [(drone.x, drone.y) for drone in mapped.drones]
        tasks = [(task.x, task.y) for task in mapped.tasks]
        assert all(is_valid_coordinate(*position) for position in drones + tasks)
        assert all(cell_id(*position) in SEARCHABLE_CELLS for position in drones + tasks)
        assert len(drones) == len(set(drones))
        assert len(tasks) == len(set(tasks))
        assert set(drones).isdisjoint(mapped.blocked_cells | mapped.restricted_cells)
        assert set(tasks).isdisjoint(mapped.blocked_cells | mapped.restricted_cells)


def test_mapping_keeps_launchpad_separate_from_dataset_entities():
    for scenario in ScenarioLoader().load_all():
        mapped = map_scenario_to_canonical(scenario)
        assert all((drone.x, drone.y) != LAUNCHPAD for drone in mapped.drones)
        assert all((task.x, task.y) != LAUNCHPAD for task in mapped.tasks)


def test_mapped_scenarios_execute_canonical_allocation_and_movement():
    for scenario in ScenarioLoader().load_all():
        engine = HexSimulationEngine(map_scenario_to_canonical(scenario))
        coordinator = CentralizedCoordinator(engine)
        initial = coordinator.allocate()
        assert any(
            assignment["status"] in {"assigned", "unreachable"}
            for assignment in initial["assignments"].values()
        )
        advanced = coordinator.advance(5)
        assert advanced["engine"]["tick"] == 5
        assert advanced["engine"]["coverage"]["visited_cells"] > 0


def test_each_scenario_has_explicit_mapping_configuration():
    assert set(MAPPING_CONFIGS) == {"earthquake", "cyclone", "flood"}
    for config in MAPPING_CONFIGS.values():
        assert config.source_width == 20
        assert config.source_height == 20
        assert config.operational_bounds[0] <= config.offset_col
        assert config.operational_bounds[1] >= config.offset_col + 19
        assert config.canonical_launchpad == LAUNCHPAD
        assert mapped_base_position(
            next(
                scenario_id
                for scenario_id, item in MAPPING_CONFIGS.items()
                if item is config
            ),
            config.source_base_position,
        ) != config.canonical_launchpad
