"""Authoritative in-memory mission state for future execution engines."""

from __future__ import annotations

from copy import deepcopy
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from typing import Iterable, Mapping

from app.simulation.drone_state import DroneState
from app.simulation.grid import (
    COLS,
    ROWS,
    SEARCHABLE_CELLS,
    is_valid_coordinate,
)


class MissionStatus(str, Enum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CoordinationMode(str, Enum):
    CENTRALIZED = "centralized"
    DECENTRALIZED = "decentralized"
    HYBRID = "hybrid"
    CENTRALIZED_RECOVERY = "centralized_recovery"


class InvalidMissionTransition(ValueError):
    """Raised when a mission lifecycle transition is not permitted."""


@dataclass
class _ZoneRecord:
    zone_id: str
    cell_ids: frozenset[int]
    assigned_drone_ids: set[str] = field(default_factory=set)
    completed: bool = False


@dataclass
class _NetworkRecord:
    controller_available: bool = True
    partition_groups: dict[str, set[str]] = field(default_factory=dict)


class MissionStateManager:
    """Thread-safe authoritative state store; it never advances time itself."""

    _TRANSITIONS: dict[MissionStatus, frozenset[MissionStatus]] = {
        MissionStatus.CREATED: frozenset({MissionStatus.READY, MissionStatus.CANCELLED, MissionStatus.FAILED}),
        MissionStatus.READY: frozenset({MissionStatus.RUNNING, MissionStatus.CANCELLED, MissionStatus.FAILED}),
        MissionStatus.RUNNING: frozenset({
            MissionStatus.PAUSED,
            MissionStatus.COMPLETED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
        }),
        MissionStatus.PAUSED: frozenset({
            MissionStatus.RUNNING,
            MissionStatus.COMPLETED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
        }),
        MissionStatus.COMPLETED: frozenset(),
        MissionStatus.FAILED: frozenset(),
        MissionStatus.CANCELLED: frozenset(),
    }

    def __init__(
        self,
        mission_id: str,
        *,
        coordination_mode: CoordinationMode | str = CoordinationMode.CENTRALIZED,
        event_history_limit: int = 100,
        mission_cell_ids: Iterable[int] = SEARCHABLE_CELLS,
    ) -> None:
        if not isinstance(mission_id, str) or not mission_id:
            raise ValueError("mission_id must be a non-empty string")
        try:
            mode = CoordinationMode(coordination_mode)
        except (TypeError, ValueError) as exc:
            raise ValueError("coordination_mode is invalid") from exc
        if (
            isinstance(event_history_limit, bool)
            or not isinstance(event_history_limit, int)
            or event_history_limit < 1
        ):
            raise ValueError("event_history_limit must be a positive integer")
        cells = frozenset(mission_cell_ids)
        if not cells or not cells.issubset(SEARCHABLE_CELLS):
            raise ValueError("mission_cell_ids must be non-empty searchable cell IDs")
        self.mission_id = mission_id
        self._status = MissionStatus.CREATED
        self._coordination_mode = mode
        self._tick = 0
        self._drones: dict[str, DroneState] = {}
        self._zones: dict[str, _ZoneRecord] = {}
        self._network = _NetworkRecord()
        self._queen_id: str | None = None
        self._leadership_epoch = 0
        self._failures: list[dict[str, object]] = []
        self._coverage: set[int] = set()
        self._mission_cells = cells
        self._event_history_limit = event_history_limit
        self._events: list[dict[str, object]] = []
        self._event_counts: Counter[str] = Counter()
        self._event_sequence = 0
        self._lock = RLock()

    @property
    def status(self) -> MissionStatus:
        return self._status

    @property
    def tick(self) -> int:
        return self._tick

    def register_drone(self, drone: DroneState) -> None:
        with self._lock:
            if not isinstance(drone, DroneState):
                raise TypeError("drone must be a canonical DroneState")
            if drone.drone_id in self._drones:
                raise ValueError(f"Drone is already registered: {drone.drone_id}")
            if not is_valid_coordinate(*drone.position):
                raise ValueError(f"Drone position is invalid: {drone.position!r}")
            self._drones[drone.drone_id] = deepcopy(drone)
            self._record_event("drone_registered", drone_id=drone.drone_id)

    def register_zone(self, zone_id: str, cell_ids: Iterable[int]) -> None:
        with self._lock:
            if not isinstance(zone_id, str) or not zone_id:
                raise ValueError("zone_id must be a non-empty string")
            if zone_id in self._zones:
                raise ValueError(f"Zone is already registered: {zone_id}")
            cells = frozenset(cell_ids)
            if not cells or not cells.issubset(self._mission_cells):
                raise ValueError("zone cell_ids must be non-empty mission cells")
            self._zones[zone_id] = _ZoneRecord(zone_id, cells)
            self._record_event("zone_registered", zone_id=zone_id)

    def update_drone(self, drone_id: str, drone: DroneState) -> None:
        with self._lock:
            self._require_drone(drone_id)
            if not isinstance(drone, DroneState):
                raise TypeError("drone must be a canonical DroneState")
            if drone.drone_id != drone_id:
                raise ValueError("drone_id does not match the registered drone")
            self._drones[drone_id] = deepcopy(drone)
            self._record_event("drone_updated", drone_id=drone_id)

    def update_network_state(
        self,
        *,
        controller_available: bool,
        partition_groups: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        with self._lock:
            if not isinstance(controller_available, bool):
                raise TypeError("controller_available must be a boolean")
            groups = self._validate_partition_groups(partition_groups or {})
            previous_available = self._network.controller_available
            self._network = _NetworkRecord(controller_available, groups)
            self._record_event("network_updated")
            if previous_available and not controller_available:
                self._record_event("controller_disconnected")
            elif not previous_available and controller_available:
                self._record_event("controller_reconnected")

    def update_controller_state(self, available: bool) -> None:
        self.update_network_state(
            controller_available=available,
            partition_groups=self._network.partition_groups,
        )

    def set_coordination_mode(self, mode: CoordinationMode | str) -> None:
        """Transition coordination authority during approved hybrid recovery."""

        try:
            target = CoordinationMode(mode)
        except (TypeError, ValueError) as exc:
            raise ValueError("coordination_mode is invalid") from exc
        with self._lock:
            current = self._coordination_mode
            if target is current:
                return
            allowed = {
                CoordinationMode.HYBRID: {CoordinationMode.CENTRALIZED_RECOVERY},
                CoordinationMode.CENTRALIZED_RECOVERY: {CoordinationMode.CENTRALIZED},
            }
            if target not in allowed.get(current, set()):
                raise InvalidMissionTransition(
                    f"Invalid coordination transition: {current.value} -> {target.value}"
                )
            self._coordination_mode = target
            self._record_event(
                "coordination_mode_changed",
                details={"from": current.value, "to": target.value},
            )

    def update_drone_role(
        self,
        drone_id: str,
        role: "DroneRole",
        leadership_epoch: int,
    ) -> None:
        """Safely synchronize a drone role with the committed leadership term."""

        from app.simulation.drone_state import DroneRole

        with self._lock:
            drone = self._require_drone(drone_id)
            try:
                target_role = DroneRole(role)
            except (TypeError, ValueError) as exc:
                raise ValueError("role is invalid") from exc
            if (
                isinstance(leadership_epoch, bool)
                or not isinstance(leadership_epoch, int)
                or leadership_epoch < self._leadership_epoch
            ):
                raise ValueError("leadership_epoch must be monotonic and non-negative")
            if target_role is DroneRole.QUEEN:
                if self._queen_id != drone_id:
                    raise ValueError("only the committed Queen can have Queen role")
                if not drone.operational or not drone.flight_controller_healthy:
                    raise ValueError("an unavailable drone cannot become Queen")
                if drone.communication_link.value == "none":
                    raise ValueError("a disconnected drone cannot become Queen")
                if drone.status.value in {
                    "failed",
                    "disconnected",
                    "returning",
                    "parked",
                    "stalled",
                }:
                    raise ValueError("an unavailable drone cannot become Queen")
            if target_role is DroneRole.QUEEN and self._queen_id not in {None, drone_id}:
                raise ValueError("another Queen is already committed")
            updated = deepcopy(drone)
            updated.role = target_role
            updated.queen_leadership_epoch = leadership_epoch
            self._drones[drone_id] = updated
            self._record_event(
                "drone_role_updated",
                drone_id=drone_id,
                details={
                    "role": target_role.value,
                    "leadership_epoch": leadership_epoch,
                },
            )

    def update_queen(self, queen_id: str | None, leadership_epoch: int) -> None:
        with self._lock:
            if (
                isinstance(leadership_epoch, bool)
                or not isinstance(leadership_epoch, int)
                or leadership_epoch < self._leadership_epoch
            ):
                raise ValueError("leadership_epoch must be monotonic and non-negative")
            if queen_id is not None:
                drone = self._require_drone(queen_id)
                if (
                    not drone.operational
                    or not drone.flight_controller_healthy
                    or drone.communication_link.value == "none"
                    or drone.status.value
                    in {"failed", "disconnected", "returning", "parked", "stalled"}
                ):
                    raise ValueError("an unavailable drone cannot become Queen")
            previous_queen_id = self._queen_id
            self._queen_id = queen_id
            self._leadership_epoch = leadership_epoch
            self._record_event(
                "queen_updated",
                drone_id=queen_id,
                details={
                    "previous_queen_id": previous_queen_id,
                    "leadership_epoch": leadership_epoch,
                },
            )
            if queen_id is not None and queen_id != previous_queen_id:
                self._record_event(
                    "queen_elected",
                    drone_id=queen_id,
                    details={"leadership_epoch": leadership_epoch},
                )

    def record_event(
        self,
        event_type: str,
        *,
        drone_id: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        with self._lock:
            if drone_id is not None:
                self._require_drone(drone_id)
            self._record_event(event_type, drone_id=drone_id, details=details)

    def event_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._event_counts)

    def assign_zone(self, zone_id: str, drone_id: str) -> None:
        with self._lock:
            zone = self._require_zone(zone_id)
            self._require_drone(drone_id)
            zone.assigned_drone_ids.add(drone_id)
            self._record_event("zone_assigned", drone_id=drone_id, zone_id=zone_id)

    def release_zone(self, zone_id: str, drone_id: str, *, reason: str) -> None:
        with self._lock:
            zone = self._require_zone(zone_id)
            self._require_drone(drone_id)
            if not isinstance(reason, str) or not reason:
                raise ValueError("reason must be a non-empty string")
            zone.assigned_drone_ids.discard(drone_id)
            self._record_event(
                "zone_released",
                drone_id=drone_id,
                zone_id=zone_id,
                details={"reason": reason},
            )

    def mark_zone_complete(self, zone_id: str, completed: bool = True) -> None:
        with self._lock:
            zone = self._require_zone(zone_id)
            if not isinstance(completed, bool):
                raise TypeError("completed must be a boolean")
            zone.completed = completed
            self._record_event("zone_completion_updated", zone_id=zone_id)

    def update_coverage(self, cell_ids: Iterable[int]) -> None:
        with self._lock:
            cells = set(cell_ids)
            if not cells.issubset(self._mission_cells):
                raise ValueError("coverage contains cells outside the mission area")
            self._coverage.update(cells)
            self._record_event("coverage_updated")

    def record_tick(self, tick: int) -> None:
        """Record an engine-owned tick; this manager never increments time."""

        with self._lock:
            if (
                isinstance(tick, bool)
                or not isinstance(tick, int)
                or tick < self._tick
            ):
                raise ValueError("tick must be a monotonic non-negative integer")
            self._tick = tick
            self._record_event("tick_recorded")

    def record_failure(
        self,
        failure_type: str,
        *,
        drone_id: str | None = None,
        zone_id: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        with self._lock:
            if not isinstance(failure_type, str) or not failure_type:
                raise ValueError("failure_type must be a non-empty string")
            if drone_id is not None:
                self._require_drone(drone_id)
            if zone_id is not None:
                self._require_zone(zone_id)
            failure = {
                "type": failure_type,
                "tick": self._tick,
                "drone_id": drone_id,
                "zone_id": zone_id,
                "details": deepcopy(dict(details or {})),
            }
            self._failures.append(failure)
            if failure_type == "landing_unavailable":
                self._record_event(
                    "landing_attempt_failed",
                    drone_id=drone_id,
                    details=dict(details or {}),
                )
            self._record_event(
                "failure_recorded",
                drone_id=drone_id,
                zone_id=zone_id,
                details={"failure_type": failure_type, **dict(details or {})},
            )

    def change_status(self, status: MissionStatus | str) -> None:
        with self._lock:
            try:
                target = MissionStatus(status)
            except (TypeError, ValueError) as exc:
                raise InvalidMissionTransition("Unknown mission status") from exc
            if target not in self._TRANSITIONS[self._status]:
                raise InvalidMissionTransition(
                    f"Cannot transition mission from {self._status.value} to {target.value}"
                )
            previous = self._status
            self._status = target
            self._record_event(
                "mission_status_changed",
                details={"from": previous.value, "to": target.value},
            )

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            snapshot = {
                "mission_id": self.mission_id,
                "tick": self._tick,
                "status": self._status.value,
                "coordination_mode": self._coordination_mode.value,
                "grid": {"columns": COLS, "rows": ROWS},
                "mission_cells": sorted(self._mission_cells),
                "drones": {
                    drone_id: _serialize_drone(drone)
                    for drone_id, drone in self._drones.items()
                },
                "zones": {
                    zone_id: {
                        "zone_id": zone.zone_id,
                        "cell_ids": sorted(zone.cell_ids),
                        "assigned_drone_ids": sorted(zone.assigned_drone_ids),
                        "completed": zone.completed,
                    }
                    for zone_id, zone in self._zones.items()
                },
                "network": {
                    "controller_available": self._network.controller_available,
                    "partition_groups": {
                        group_id: sorted(drone_ids)
                        for group_id, drone_ids in self._network.partition_groups.items()
                    },
                },
                "queen": {
                    "drone_id": self._queen_id,
                    "leadership_epoch": self._leadership_epoch,
                },
                "failures": deepcopy(self._failures),
                "coverage": {
                    "visited_cell_ids": sorted(self._coverage),
                    "visited_cells": len(self._coverage),
                    "mission_cells": len(self._mission_cells),
                    "percentage": round(100 * len(self._coverage) / len(self._mission_cells), 2),
                },
                "events": deepcopy(self._events),
            }
            return deepcopy(snapshot)

    def _record_event(
        self,
        event_type: str,
        *,
        drone_id: str | None = None,
        zone_id: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self._event_counts[event_type] += 1
        self._event_sequence += 1
        self._events.append({
            "sequence": self._event_sequence,
            "tick": self._tick,
            "type": event_type,
            "drone_id": drone_id,
            "zone_id": zone_id,
            "details": deepcopy(dict(details or {})),
        })
        del self._events[:-self._event_history_limit]

    def _require_drone(self, drone_id: str) -> DroneState:
        if drone_id not in self._drones:
            raise KeyError(f"Unknown drone: {drone_id}")
        return self._drones[drone_id]

    def _require_zone(self, zone_id: str) -> _ZoneRecord:
        if zone_id not in self._zones:
            raise KeyError(f"Unknown zone: {zone_id}")
        return self._zones[zone_id]

    def _validate_partition_groups(
        self,
        groups: Mapping[str, Iterable[str]],
    ) -> dict[str, set[str]]:
        validated: dict[str, set[str]] = {}
        for group_id, drone_ids in groups.items():
            if not isinstance(group_id, str) or not group_id:
                raise ValueError("partition group IDs must be non-empty strings")
            ids = set(drone_ids)
            unknown = ids.difference(self._drones)
            if unknown:
                raise KeyError(f"Unknown drones in partition group: {sorted(unknown)}")
            validated[group_id] = ids
        return validated


def _serialize_drone(drone: DroneState) -> dict[str, object]:
    return {
        "drone_id": drone.drone_id,
        "position": list(drone.position),
        "home_position": list(drone.home_position),
        "battery_percentage": drone.battery_percentage,
        "soc": drone.soc,
        "nominal_capacity_wh": drone.nominal_capacity_wh,
        "effective_capacity_wh": drone.effective_capacity_wh,
        "available_energy_wh": drone.available_energy_wh,
        "battery_health": drone.battery_health,
        "temperature_c": drone.temperature_c,
        "status": drone.status.value,
        "role": drone.role.value,
        "assigned_zone": drone.assigned_zone,
        "assigned_work_ids": list(drone.assigned_work_ids),
        "pending_work_queue": list(drone.pending_work_queue),
        "communication_link": drone.communication_link.value,
        "communication_group": drone.communication_group,
        "operational": drone.operational,
        "flight_controller_healthy": drone.flight_controller_healthy,
        "pending_workload": drone.pending_workload,
        "reverse_sweep": drone.reverse_sweep,
        "queen_leadership_epoch": drone.queen_leadership_epoch,
        "last_heartbeat": drone.last_heartbeat,
        "heartbeat_interval": drone.heartbeat_interval,
        "completed_work_ids": list(drone.completed_work_ids),
        "visited_cell_ids": sorted(drone.visited_cell_ids),
        "sensor_coverage_cell_ids": sorted(drone.sensor_coverage_cell_ids),
        "landing_location": list(drone.landing_location) if drone.landing_location else None,
        "battery_at_landing": drone.battery_at_landing,
    }
