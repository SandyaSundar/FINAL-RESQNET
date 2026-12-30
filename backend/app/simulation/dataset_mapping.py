"""Explicit mapping from the rectangular disaster datasets to the hex grid."""

from __future__ import annotations

from dataclasses import dataclass

from app.simulation.grid import (
    COLS,
    LAUNCHPAD,
    ROWS,
    SEARCHABLE_CELLS,
    cell_id,
    is_valid_coordinate,
)
from app.simulation.loader import (
    CandidateDetection,
    DroneDefinition,
    ScenarioDefinition,
    TaskDefinition,
)


class DatasetMappingError(ValueError):
    """Raised when a scenario cannot be embedded without data loss."""


@dataclass(frozen=True)
class ScenarioMappingConfig:
    source_width: int
    source_height: int
    offset_col: int
    offset_row: int
    operational_bounds: tuple[int, int, int, int]
    source_base_position: tuple[int, int]
    canonical_launchpad: tuple[int, int] = LAUNCHPAD
    method: str = "unit-scale translation"
    source_cell_size_metres: int = 25
    canonical_cell_size_metres: float = 29.0
    limitation: str = (
        "No geographic coordinates are provided; source cell topology is preserved "
        "without physical resampling."
    )


MAPPING_CONFIGS: dict[str, ScenarioMappingConfig] = {
    "earthquake": ScenarioMappingConfig(20, 20, 3, 7, (3, 22, 7, 26), (0, 0)),
    "cyclone": ScenarioMappingConfig(20, 20, 3, 6, (3, 22, 6, 25), (0, 19)),
    "flood": ScenarioMappingConfig(20, 20, 3, 6, (3, 22, 6, 25), (0, 10)),
}


def mapping_config(scenario_id: str) -> ScenarioMappingConfig:
    try:
        return MAPPING_CONFIGS[scenario_id]
    except KeyError as exc:
        raise DatasetMappingError(
            f"No canonical mapping configuration exists for scenario {scenario_id!r}"
        ) from exc


def map_scenario_to_canonical(
    scenario: ScenarioDefinition,
) -> ScenarioDefinition:
    """Translate all source spatial entities by the scenario's configured offset."""

    config = mapping_config(scenario.scenario_id)
    if (scenario.width, scenario.height) != (
        config.source_width,
        config.source_height,
    ):
        raise DatasetMappingError("Scenario dimensions do not match mapping configuration")

    def transform(
        position: tuple[int, int],
        *,
        require_searchable: bool = False,
    ) -> tuple[int, int]:
        mapped = (position[0] + config.offset_col, position[1] + config.offset_row)
        if not is_valid_coordinate(*mapped):
            raise DatasetMappingError(f"Mapped coordinate is outside canonical grid: {mapped!r}")
        if require_searchable and cell_id(*mapped) not in SEARCHABLE_CELLS:
            raise DatasetMappingError(f"Mapped coordinate is outside searchable area: {mapped!r}")
        return mapped

    blocked = frozenset(transform(position) for position in scenario.blocked_cells)
    restricted = frozenset(transform(position) for position in scenario.restricted_cells)
    if blocked & restricted:
        raise DatasetMappingError("Mapped blocked and restricted cells overlap")

    drones = tuple(
        DroneDefinition(
            drone.drone_id,
            drone.drone_type,
            *transform((drone.x, drone.y), require_searchable=True),
            drone.initial_status,
        )
        for drone in scenario.drones
    )
    drone_positions = [((drone.x, drone.y)) for drone in drones]
    if len(drone_positions) != len(set(drone_positions)):
        raise DatasetMappingError("Mapping introduced duplicate drone positions")

    tasks = tuple(
        TaskDefinition(
            task.task_id,
            task.task_type,
            *transform((task.x, task.y), require_searchable=True),
            task.priority,
            task.required_drones,
            task.deadline_s,
        )
        for task in scenario.tasks
    )
    task_positions = [((task.x, task.y)) for task in tasks]
    if len(task_positions) != len(set(task_positions)):
        raise DatasetMappingError("Mapping introduced duplicate task positions")
    if set(task_positions) & (set(blocked) | set(restricted)):
        raise DatasetMappingError("Mapping placed a task in a blocked or restricted cell")
    if set(drone_positions) & (set(blocked) | set(restricted)):
        raise DatasetMappingError("Mapping placed a drone in a blocked or restricted cell")

    candidates = tuple(
        CandidateDetection(
            candidate.candidate_id,
            *transform((candidate.x, candidate.y)),
            candidate.verification_status,
        )
        for candidate in scenario.candidate_detections
    )
    return ScenarioDefinition(
        scenario.scenario_id,
        scenario.name,
        scenario.disaster_type,
        scenario.seed,
        COLS,
        ROWS,
        scenario.grid,
        blocked,
        restricted,
        tasks,
        drones,
        candidates,
    )


def mapped_base_position(scenario_id: str, source_base: tuple[int, int]) -> tuple[int, int]:
    """Return the mapped dataset base for diagnostics; it is not the launchpad."""

    config = mapping_config(scenario_id)
    mapped = (source_base[0] + config.offset_col, source_base[1] + config.offset_row)
    if not is_valid_coordinate(*mapped):
        raise DatasetMappingError(f"Mapped base is outside canonical grid: {mapped!r}")
    return mapped
