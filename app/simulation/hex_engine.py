"""Canonical hexagonal simulation engine.

Scenario coordinates are mapped explicitly from ``(x, y)`` to canonical
``(col, row)`` coordinates without scaling or rotation. The legacy datasets
are rectangular, so cells outside the canonical searchable mask are not
enterable by this engine.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Iterable
from uuid import uuid4

from app.mission.state_manager import (
    CoordinationMode,
    MissionStateManager,
    MissionStatus,
)
from app.simulation.drone_state import (
    CommunicationLink,
    DroneState,
    DroneStatus,
)
from app.simulation.dataset_mapping import mapping_config, mapped_base_position
from app.algorithms.battery_capacity import CAP_WH, FLOOR, V_AIR, power_w
from app.algorithms.launch_pad import Drone as LaunchPadDrone
from app.algorithms.launch_pad import DroneSpec, leg_wh, max_radius_m, usable_wh
from app.simulation.grid import (
    LAUNCHPAD,
    SEARCHABLE_CELLS,
    SIZE_METRES,
    cell_id,
    hex_distance,
    is_valid_coordinate,
    neighbours,
)
from app.simulation.loader import ScenarioDefinition, TaskDefinition
from app.simulation.performance_metrics import build_performance_metrics

MAX_TICKS_PER_ADVANCE = 1000
LOW_BATTERY_PERCENT = FLOOR * 100.0


class HexEngineError(ValueError):
    """Base error for invalid hex-engine operations."""


class UnreachablePath(HexEngineError):
    """Raised when no valid hex path exists."""


@dataclass
class HexTaskState:
    definition: TaskDefinition
    target: tuple[int, int]
    status: str = "pending"
    assigned_to: str | None = None


class HexSimulationEngine:
    """Deterministic hex movement and coverage execution layer."""

    def __init__(
        self,
        scenario: ScenarioDefinition,
        coordination_mode: CoordinationMode | str = CoordinationMode.CENTRALIZED,
        *,
        mission_id: str | None = None,
    ) -> None:
        self.scenario = scenario
        try:
            self.coordination_mode = CoordinationMode(coordination_mode)
        except (TypeError, ValueError) as exc:
            allowed = ", ".join(mode.value for mode in CoordinationMode)
            raise HexEngineError(f"coordination_mode must be one of: {allowed}") from exc

        self.run_id = str(uuid4())
        self.tick = 0
        self._blocked_cells = self._convert_cells(scenario.blocked_cells)
        self._restricted_cells = self._convert_cells(scenario.restricted_cells)
        self._mission_cells = frozenset(
            SEARCHABLE_CELLS.difference(self._blocked_cells, self._restricted_cells)
        )
        self.state_manager = MissionStateManager(
            mission_id or self.run_id,
            coordination_mode=self.coordination_mode.value,
            mission_cell_ids=self._mission_cells,
        )
        self._drones: dict[str, DroneState] = {}
        self._goals: dict[str, tuple[int, int]] = {}
        self._landing_slots: tuple[tuple[int, int], ...] = ()
        self._landing_assignments: dict[str, tuple[int, int]] = {}
        self._movement_steps = 0
        self._distance_travelled = 0
        self._energy_consumed_wh = 0.0
        self._task_assignment_counts: dict[str, int] = {}
        self._tasks = self._create_tasks(scenario.tasks)
        self._unsupported_task_ids: list[str] = []
        self._lock = RLock()
        try:
            self.operational_base = mapped_base_position(
                scenario.scenario_id,
                mapping_config(scenario.scenario_id).source_base_position,
            )
        except ValueError:
            self.operational_base = LAUNCHPAD
        self._landing_slots = self._build_landing_slots()
        self._validate_initial_positions(scenario)
        self._register_initial_state(scenario)
        self._current_timeframe = "T1"
        self._priority_prediction: dict[str, object] = {}
        self._predicted_priority_zones: list[str] = []
        self._initialize_priority_prediction()
        self.state_manager.change_status(MissionStatus.READY)

    @property
    def searchable_cell_count(self) -> int:
        return len(self._mission_cells)

    @property
    def blocked_cells(self) -> frozenset[int]:
        return frozenset(self._blocked_cells)

    @property
    def restricted_cells(self) -> frozenset[int]:
        return frozenset(self._restricted_cells)

    @property
    def landing_slots(self) -> tuple[tuple[int, int], ...]:
        return self._landing_slots

    def is_traversable(self, position: tuple[int, int]) -> bool:
        if not is_valid_coordinate(*position):
            return False
        identifier = cell_id(*position)
        inside_search_region = (
            self.scenario.scenario_id not in {"earthquake", "cyclone", "flood"}
            or identifier in self._mission_cells
            or position in {LAUNCHPAD, self.operational_base}
        )
        return (
            inside_search_region
            and identifier not in self._blocked_cells
            and identifier not in self._restricted_cells
        )

    def neighbours(self, position: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        if not is_valid_coordinate(*position):
            raise HexEngineError(f"Invalid coordinate: {position!r}")
        return tuple(candidate for candidate in neighbours(*position) if self.is_traversable(candidate))

    def find_path(
        self,
        source: tuple[int, int],
        destination: tuple[int, int],
        *,
        occupied: Iterable[tuple[int, int]] = (),
        allow_occupied_destination: bool = False,
    ) -> tuple[tuple[int, int], ...]:
        self._validate_path_endpoint(source, "source")
        self._validate_path_endpoint(destination, "destination")
        if source == destination:
            return (source,)
        occupied_cells = set(occupied)
        occupied_cells.discard(source)
        if destination in occupied_cells and not allow_occupied_destination:
            raise UnreachablePath(f"Destination is occupied: {destination!r}")
        queue = deque([source])
        previous: dict[tuple[int, int], tuple[int, int] | None] = {source: None}
        while queue:
            current = queue.popleft()
            candidates = sorted(
                self.neighbours(current),
                key=lambda position: (hex_distance(position, destination), position[1], position[0]),
            )
            for candidate in candidates:
                if candidate in previous or (
                    candidate in occupied_cells and candidate != destination
                ):
                    continue
                previous[candidate] = current
                if candidate == destination:
                    return self._reconstruct_path(previous, destination)
                queue.append(candidate)
        raise UnreachablePath(f"No path from {source!r} to {destination!r}")

    def request_move(self, drone_id: str, destination: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        with self._lock:
            drone = self._require_drone(drone_id)
            if not self._movable(drone):
                raise HexEngineError(f"Drone {drone_id} cannot move in status {drone.status.value}")
            path = self.find_path(
                drone.position,
                destination,
                occupied=(state.position for state in self._drones.values() if state.drone_id != drone_id),
            )
            self._goals[drone_id] = destination
            return path

    def mark_drone_unavailable(
        self,
        drone_id: str,
        status: DroneStatus | str = DroneStatus.FAILED,
        *,
        reason: str,
    ) -> None:
        """Atomically mark a drone unavailable and cancel its movement goal."""

        with self._lock:
            drone = self._require_drone(drone_id)
            try:
                target = DroneStatus(status)
            except (TypeError, ValueError) as exc:
                raise HexEngineError("status must be a valid DroneStatus") from exc
            unavailable = {
                DroneStatus.FAILED,
                DroneStatus.DISCONNECTED,
                DroneStatus.RETURNING,
                DroneStatus.PARKED,
                DroneStatus.STALLED,
            }
            if target not in unavailable:
                raise HexEngineError("status must represent an unavailable drone")
            if not isinstance(reason, str) or not reason:
                raise HexEngineError("reason must be a non-empty string")
            if drone.status is DroneStatus.FAILED and target is not DroneStatus.FAILED:
                raise HexEngineError("a failed drone cannot become available")
            if drone.status is target and not drone.operational:
                return
            updated = deepcopy(drone)
            updated.status = target
            if target is DroneStatus.FAILED:
                updated.operational = False
            self._drones[drone_id] = updated
            self._goals.pop(drone_id, None)
            try:
                self.state_manager.update_drone(drone_id, updated)
                self.state_manager.record_failure(
                    "drone_unavailable",
                    drone_id=drone_id,
                    details={"reason": reason, "status": target.value},
                )
            except Exception:
                self._drones[drone_id] = drone
                self.state_manager.update_drone(drone_id, drone)
                raise

    def assign_task(self, task_id: str, drone_id: str) -> None:
        """Assign one pending task through the engine-owned task registry."""

        with self._lock:
            task = self._require_task(task_id)
            drone = self._require_drone(drone_id)
            if task.status == "completed":
                raise HexEngineError(f"Task {task_id} is already completed")
            if task.status == "deferred_outside_search_mask":
                raise HexEngineError(f"Task {task_id} is outside the search mask")
            if task.assigned_to is not None:
                if task.assigned_to == drone_id:
                    return
                raise HexEngineError(f"Task {task_id} is already assigned")
            if not self._movable(drone):
                raise HexEngineError(f"Drone {drone_id} is unavailable")
            if any(
                other.status in {"assigned", "pending"} and other.assigned_to == drone_id
                for other in self._tasks.values()
                if other is not task
            ):
                raise HexEngineError(f"Drone {drone_id} already owns active work")
            previous_task = (task.status, task.assigned_to)
            previous_drone = deepcopy(drone)
            task.status = "assigned"
            task.assigned_to = drone_id
            if task_id not in drone.assigned_work_ids:
                drone.assigned_work_ids.append(task_id)
            if task_id not in drone.pending_work_queue:
                drone.pending_work_queue.append(task_id)
            try:
                self.state_manager.assign_zone(task_id, drone_id)
                self.state_manager.update_drone(drone_id, drone)
            except Exception:
                task.status, task.assigned_to = previous_task
                self._drones[drone_id] = previous_drone
                self.state_manager.release_zone(
                    task_id,
                    drone_id,
                    reason="assignment_rollback",
                )
                self.state_manager.update_drone(drone_id, previous_drone)
                raise
            previous_assignments = self._task_assignment_counts.get(task_id, 0)
            self._task_assignment_counts[task_id] = previous_assignments + 1
            if previous_assignments:
                self.state_manager.record_event(
                    "task_reassigned",
                    drone_id=drone_id,
                    details={"task_id": task_id, "assignment_number": previous_assignments + 1},
                )

    def release_assignment(self, task_id: str, *, reason: str) -> None:
        """Release unfinished task work while retaining all coverage."""

        with self._lock:
            task = self._require_task(task_id)
            if task.status == "completed":
                raise HexEngineError(f"Task {task_id} is already completed")
            if not isinstance(reason, str) or not reason:
                raise HexEngineError("reason must be a non-empty string")
            previous_drone_id = task.assigned_to
            if previous_drone_id is not None:
                drone = self._require_drone(previous_drone_id)
                updated = deepcopy(drone)
                previous_status = task.status
                updated.assigned_work_ids = [
                    item for item in updated.assigned_work_ids if item != task_id
                ]
                updated.pending_work_queue = [
                    item for item in updated.pending_work_queue if item != task_id
                ]
                task.assigned_to = None
                task.status = "pending"
                try:
                    self.state_manager.release_zone(task_id, previous_drone_id, reason=reason)
                    self._drones[previous_drone_id] = updated
                    self.state_manager.update_drone(previous_drone_id, updated)
                except Exception:
                    task.assigned_to = previous_drone_id
                    task.status = previous_status
                    self._drones[previous_drone_id] = drone
                    self.state_manager.assign_zone(task_id, previous_drone_id)
                    self.state_manager.update_drone(previous_drone_id, drone)
                    raise
            else:
                task.status = "pending"

    def _require_task(self, task_id: str) -> HexTaskState:
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise KeyError(f"Unknown task: {task_id}") from exc


    def _initialize_priority_prediction(self) -> None:
        try:
            from app.algorithms.priority_prediction import predict_priority_zones
            prediction = predict_priority_zones(
                self.scenario.scenario_id,
                timeframe=self._current_timeframe,
            )
            self._apply_priority_prediction(prediction)
        except Exception as exc:
            print(f"[HexEngine] Priority prediction initialization deferred: {exc}")

    def _apply_priority_prediction(self, prediction: dict[str, object]) -> None:
        self._priority_prediction = prediction
        self._predicted_priority_zones = list(prediction.get("priority_zones", []))
        updates = prediction.get("task_priority_updates", {})
        for task_id, new_priority in updates.items():
            if task_id in self._tasks:
                task = self._tasks[task_id]
                from dataclasses import replace
                task.definition = replace(task.definition, priority=new_priority)
        try:
            self.state_manager._record_event(
                "priority_zones_predicted",
                details={
                    "timeframe": prediction.get("timeframe"),
                    "priority_zones": self._predicted_priority_zones,
                },
            )
        except Exception:
            pass

    def _check_timeframe_update(self) -> None:
        elapsed_s = self.tick * 2
        target_tf = "T3" if elapsed_s >= 240 else "T2" if elapsed_s >= 120 else "T1"
        if target_tf != self._current_timeframe:
            self._current_timeframe = target_tf
            try:
                from app.algorithms.priority_prediction import predict_priority_zones
                assignments = {
                    t.assigned_to: t.definition.task_id
                    for t in self._tasks.values()
                    if t.assigned_to
                }
                prediction = predict_priority_zones(
                    self.scenario.scenario_id,
                    timeframe=target_tf,
                    drone_assignments=assignments,
                )
                self._apply_priority_prediction(prediction)
            except Exception as exc:
                print(f"[HexEngine] Error updating priority prediction for {target_tf}: {exc}")

    def advance(self, ticks: int = 1) -> dict[str, object]:
        if (
            isinstance(ticks, bool)
            or not isinstance(ticks, int)
            or not 1 <= ticks <= MAX_TICKS_PER_ADVANCE
        ):
            raise HexEngineError(f"ticks must be between 1 and {MAX_TICKS_PER_ADVANCE}")
        if self.state_manager.status is MissionStatus.READY:
            self.state_manager.change_status(MissionStatus.RUNNING)
        for _ in range(ticks):
            self.tick += 1
            self.state_manager.record_tick(self.tick)
            self._check_timeframe_update()
            self._execute_movements()
            self._execute_search_and_tasks()
            if self._mission_complete():
                self.state_manager.change_status(MissionStatus.COMPLETED)
                break
        return self.get_state()

    def update_controller_state(
        self,
        available: bool,
        partition_groups: dict[str, Iterable[str]] | None = None,
    ) -> None:
        self.state_manager.update_network_state(
            controller_available=available,
            partition_groups=partition_groups,
        )

    def record_heartbeat(self, drone_id: str) -> None:
        """Record a heartbeat received at the current simulation tick."""

        with self._lock:
            drone = self._require_drone(drone_id)
            updated = deepcopy(drone)
            updated.last_heartbeat = self.tick
            self._drones[drone_id] = updated
            self.state_manager.update_drone(drone_id, updated)

    def record_failure(
        self,
        failure_type: str,
        *,
        drone_id: str | None = None,
        zone_id: str | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        self.state_manager.record_failure(
            failure_type,
            drone_id=drone_id,
            zone_id=zone_id,
            details=details,
        )

    def get_state(self) -> dict[str, object]:
        state = self.state_manager.snapshot()
        state.update({
            "run_id": self.run_id,
            "scenario_id": self.scenario.scenario_id,
            "grid": {
                "columns": 25,
                "rows": 35,
                "searchable_cell_ids": sorted(self._mission_cells),
                "blocked_cell_ids": sorted(self._blocked_cells),
                "restricted_cell_ids": sorted(self._restricted_cells),
                "launchpad": list(LAUNCHPAD),
                "operational_base": list(self.operational_base),
            },
            "priority_prediction": deepcopy(self._priority_prediction),
            "predicted_priority_zones": list(self._predicted_priority_zones),
            "tasks": {
                task_id: {
                    "task_id": task_id,
                    "target": list(task.target),
                    "status": task.status,
                    "assigned_to": task.assigned_to,
                    "priority": task.definition.priority,
                }
                for task_id, task in self._tasks.items()
            },
            "deferred_task_ids": list(self._unsupported_task_ids),
            "landing": {
                "operational_base": list(self.operational_base),
                "slots": [list(slot) for slot in self._landing_slots],
                "occupancy": {
                    drone_id: list(slot)
                    for drone_id, slot in sorted(self._landing_assignments.items())
                },
            },
        })
        state["performance_metrics"] = build_performance_metrics(
            state,
            movement_steps=self._movement_steps,
            distance_travelled=self._distance_travelled,
            energy_consumed_wh=round(self._energy_consumed_wh, 6),
            event_counts=self.state_manager.event_counts(),
        )
        return deepcopy(state)

    def _create_tasks(self, definitions: Iterable[TaskDefinition]) -> dict[str, HexTaskState]:
        tasks: dict[str, HexTaskState] = {}
        for definition in definitions:
            target = self._source_to_canonical((definition.x, definition.y))
            if definition.task_id in tasks:
                raise HexEngineError(f"Duplicate task ID: {definition.task_id}")
            tasks[definition.task_id] = HexTaskState(definition, target)
        if self.scenario.scenario_id in {"earthquake", "cyclone", "flood"}:
            covered_targets = {cell_id(*task.target) for task in tasks.values()}
            for identifier in sorted(self._mission_cells.difference(covered_targets)):
                col, row = identifier % 25, identifier // 25
                task_id = f"SEARCH-{identifier:03d}"
                tasks[task_id] = HexTaskState(
                    TaskDefinition(
                        task_id,
                        "coverage_search",
                        col,
                        row,
                        0,
                        1,
                        0,
                    ),
                    (col, row),
                )
        return tasks

    def _register_initial_state(self, scenario: ScenarioDefinition) -> None:
        for definition in scenario.drones:
            status = self._status_from_dataset(definition.initial_status)
            link = (
                CommunicationLink.OPERATOR
                if status is not DroneStatus.DISCONNECTED
                else CommunicationLink.NONE
            )
            drone = DroneState(
                drone_id=definition.drone_id,
                position=self._source_to_canonical((definition.x, definition.y)),
                home_position=self.operational_base,
                status=status,
                communication_link=link,
            )
            self._drones[drone.drone_id] = drone
            self.state_manager.register_drone(drone)

        for task in self._tasks.values():
            identifier = cell_id(*task.target)
            if identifier in self._mission_cells:
                self.state_manager.register_zone(task.definition.task_id, {identifier})
            else:
                task.status = "deferred_outside_search_mask"
                self._unsupported_task_ids.append(task.definition.task_id)

    def _validate_initial_positions(self, scenario: ScenarioDefinition) -> None:
        positions = [self._source_to_canonical((drone.x, drone.y)) for drone in scenario.drones]
        if len(positions) != len(set(positions)):
            raise HexEngineError("Drones must start on distinct canonical cells")
        if any(not self.is_traversable(position) for position in positions):
            raise HexEngineError("Initial drone positions must be traversable canonical cells")

    def _execute_movements(self) -> None:
        occupied = {drone.position for drone in self._drones.values()}
        proposals: dict[str, tuple[int, int]] = {}
        for drone_id in sorted(self._goals):
            drone = self._drones[drone_id]
            if not self._movable(drone):
                continue
            try:
                path = self.find_path(
                    drone.position,
                    self._goals[drone_id],
                    occupied=occupied - {drone.position},
                )
            except UnreachablePath:
                continue
            if len(path) > 1:
                proposals[drone_id] = path[1]

        winners: dict[tuple[int, int], str] = {}
        for drone_id in sorted(proposals):
            destination = proposals[drone_id]
            if destination in winners:
                continue
            other_positions = {
                state.position
                for other_id, state in self._drones.items()
                if other_id != drone_id and other_id not in proposals
            }
            if destination in other_positions:
                continue
            winners[destination] = drone_id

        for destination, drone_id in winners.items():
            drone = self._drones[drone_id]
            previous_position = drone.position
            previous_battery = drone.battery_percentage
            drone.position = destination
            drone.status = (
                DroneStatus.RETURNING
                if drone_id in self._landing_assignments
                else DroneStatus.SEARCHING
            )
            self._consume_movement_energy(drone)
            self._movement_steps += 1
            self._distance_travelled += hex_distance(previous_position, destination)
            self._energy_consumed_wh += (
                previous_battery - drone.battery_percentage
            ) * CAP_WH / 100.0
            self.state_manager.update_drone(drone_id, drone)
            landing_target = self._landing_assignments.get(drone_id)
            if landing_target == destination:
                self._complete_landing(drone_id)
            if drone.battery_percentage <= LOW_BATTERY_PERCENT:
                if drone.status not in {DroneStatus.RETURNING, DroneStatus.PARKED}:
                    self._prepare_low_battery_return(drone_id)
        self._goals = {
            drone_id: goal
            for drone_id, goal in self._goals.items()
            if self._drones[drone_id].position != goal
        }

    def _execute_search_and_tasks(self) -> None:
        global_coverage: set[int] = set()
        for drone_id, drone in self._drones.items():
            identifier = cell_id(*drone.position)
            if identifier in self._mission_cells:
                drone.visited_cell_ids.add(identifier)
                drone.sensor_coverage_cell_ids.add(identifier)
            global_coverage.update(drone.sensor_coverage_cell_ids)
            self.state_manager.update_drone(drone_id, drone)
        self.state_manager.update_coverage(global_coverage)

        for task_id, task in self._tasks.items():
            if task.status == "completed":
                continue
            if task.assigned_to is not None:
                owner = self._drones.get(task.assigned_to)
                matching = (
                    owner
                    if owner is not None
                    and owner.position == task.target
                    and self._movable(owner)
                    else None
                )
            else:
                matching = next(
                    (
                        drone
                        for drone in self._drones.values()
                        if drone.position == task.target and self._movable(drone)
                    ),
                    None,
                )
            if matching is not None:
                task.status = "completed"
                if task.definition.task_id in matching.pending_work_queue:
                    matching.pending_work_queue.remove(task.definition.task_id)
                if task.definition.task_id in matching.assigned_work_ids:
                    matching.assigned_work_ids.remove(task.definition.task_id)
                if task.definition.task_id not in matching.completed_work_ids:
                    matching.completed_work_ids.append(task.definition.task_id)
                self.state_manager.update_drone(matching.drone_id, matching)
                if cell_id(*task.target) in self._mission_cells:
                    self.state_manager.mark_zone_complete(task_id)

    def _mission_complete(self) -> bool:
        tasks_complete = bool(self._tasks) and all(
            task.status in {"completed", "deferred_outside_search_mask"}
            for task in self._tasks.values()
        )
        coverage = self.state_manager.snapshot()["coverage"]
        return tasks_complete or coverage["visited_cells"] == coverage["mission_cells"]

    @staticmethod
    def _consume_movement_energy(drone: DroneState) -> None:
        """Apply one simulated second of the existing hover power model per move."""

        energy_wh = power_w(5.5, 0.0, 25.0, V_AIR) / 3600.0
        battery = max(0.0, drone.battery_percentage - (energy_wh / CAP_WH) * 100.0)
        drone.battery_percentage = battery
        drone.soc = battery / 100.0
        if drone.available_energy_wh is not None:
            drone.available_energy_wh = max(0.0, drone.available_energy_wh - energy_wh)

    def _prepare_low_battery_return(self, drone_id: str) -> None:
        drone = self._drones[drone_id]
        for task_id in list(drone.assigned_work_ids):
            task = self._tasks[task_id]
            if task.status != "completed":
                self.release_assignment(task_id, reason="low_battery_return")
        slot = self._select_landing_slot(drone_id)
        if slot is None:
            drone.status = DroneStatus.STALLED
            self.state_manager.update_drone(drone_id, drone)
            self.state_manager.record_failure(
                "landing_unavailable",
                drone_id=drone_id,
                details={"reason": "no_unoccupied_landing_slot"},
            )
            return
        if not self._return_energy_available(drone, slot):
            drone.status = DroneStatus.STALLED
            self.state_manager.update_drone(drone_id, drone)
            self.state_manager.record_failure(
                "landing_unavailable",
                drone_id=drone_id,
                details={"reason": "insufficient_battery_for_return"},
            )
            return
        drone.status = DroneStatus.RETURNING
        drone.landing_location = slot
        self._landing_assignments[drone_id] = slot
        self.state_manager.update_drone(drone_id, drone)
        if drone.position == slot:
            self._complete_landing(drone_id)
            return
        try:
            self.request_move(drone_id, slot)
        except HexEngineError:
            self._landing_assignments.pop(drone_id, None)
            drone.landing_location = None
            drone.status = DroneStatus.STALLED
            self.state_manager.update_drone(drone_id, drone)
            self.state_manager.record_failure(
                "landing_unavailable",
                drone_id=drone_id,
                details={"reason": "no_valid_landing_path", "target": list(slot)},
            )

    def _build_landing_slots(self) -> tuple[tuple[int, int], ...]:
        candidates = (self.operational_base, *neighbours(*self.operational_base))
        return tuple(
            position for position in candidates
            if self.is_traversable(position)
        )

    def _select_landing_slot(self, drone_id: str) -> tuple[int, int] | None:
        occupied = set(self._landing_assignments.values())
        occupied.update(
            drone.position
            for other_id, drone in self._drones.items()
            if other_id != drone_id and drone.status is DroneStatus.PARKED
        )
        drone = self._drones[drone_id]
        available = [
            slot for slot in self._landing_slots
            if slot not in occupied or slot == drone.position
        ]
        return min(
            available,
            key=lambda slot: (hex_distance(drone.position, slot), slot[1], slot[0]),
            default=None,
        )

    @staticmethod
    def _return_energy_available(drone: DroneState, destination: tuple[int, int]) -> bool:
        spec = DroneSpec(
            capacity_wh=CAP_WH,
            health=drone.battery_health,
            reserve_pct=20.0,
        )
        available = LaunchPadDrone(
            drone.drone_id,
            drone.battery_percentage,
            spec,
            available_energy_wh=drone.available_energy_wh,
        )
        distance_m = hex_distance(drone.position, destination) * SIZE_METRES
        return (
            distance_m <= max_radius_m(available)
            and leg_wh(spec, distance_m) * 2 <= usable_wh(available)
        )

    def _complete_landing(self, drone_id: str) -> None:
        drone = self._drones[drone_id]
        drone.status = DroneStatus.PARKED
        drone.landing_location = self._landing_assignments.get(drone_id, drone.position)
        drone.battery_at_landing = drone.battery_percentage
        self._goals.pop(drone_id, None)
        self.state_manager.update_drone(drone_id, drone)
        self.state_manager.record_event(
            "landing_completed",
            drone_id=drone_id,
            details={
                "location": list(drone.landing_location),
                "battery_percentage": drone.battery_at_landing,
            },
        )

    def _convert_cells(self, cells: Iterable[tuple[int, int]]) -> set[int]:
        converted: set[int] = set()
        for source in cells:
            position = self._source_to_canonical(source)
            if is_valid_coordinate(*position):
                converted.add(cell_id(*position))
        return converted

    @staticmethod
    def _source_to_canonical(source: tuple[int, int]) -> tuple[int, int]:
        if not is_valid_coordinate(*source):
            raise HexEngineError(f"Dataset coordinate is outside canonical bounds: {source!r}")
        return source

    @staticmethod
    def _status_from_dataset(status: str) -> DroneStatus:
        mapping = {
            "idle": DroneStatus.IDLE,
            "searching": DroneStatus.SEARCHING,
            "disconnected": DroneStatus.DISCONNECTED,
            "recovering": DroneStatus.STALLED,
            "returning": DroneStatus.RETURNING,
        }
        try:
            return mapping[status]
        except KeyError as exc:
            raise HexEngineError(f"Unsupported dataset drone status: {status!r}") from exc

    @staticmethod
    def _reconstruct_path(
        previous: dict[tuple[int, int], tuple[int, int] | None],
        destination: tuple[int, int],
    ) -> tuple[tuple[int, int], ...]:
        path: list[tuple[int, int]] = []
        current: tuple[int, int] | None = destination
        while current is not None:
            path.append(current)
            current = previous[current]
        return tuple(reversed(path))

    def _validate_path_endpoint(self, position: tuple[int, int], name: str) -> None:
        if not self.is_traversable(position):
            raise HexEngineError(f"{name} is not a traversable canonical cell: {position!r}")

    @staticmethod
    def _movable(drone: DroneState) -> bool:
        return (
            drone.operational
            and drone.flight_controller_healthy
            and drone.status not in {
                DroneStatus.FAILED,
                DroneStatus.DISCONNECTED,
                DroneStatus.PARKED,
                DroneStatus.STALLED,
            }
        )

    def _require_drone(self, drone_id: str) -> DroneState:
        try:
            return self._drones[drone_id]
        except KeyError as exc:
            raise KeyError(f"Unknown drone: {drone_id}") from exc
