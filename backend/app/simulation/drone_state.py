"""Canonical backend drone state for the frontend-reference simulation model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from collections.abc import Mapping
from typing import Iterable, TypeVar

from app.simulation.grid import (
    LAUNCHPAD,
    SEARCHABLE_CELLS,
    is_valid_coordinate,
    hex_distance,
)


class DroneStatus(str, Enum):
    IDLE = "idle"
    SEARCHING = "searching"
    STALLED = "stalled"
    FAILED = "failed"
    RETURNING = "returning"
    PARKED = "parked"
    MOVING = "moving"
    DISCONNECTED = "disconnected"


class DroneRole(str, Enum):
    WORKER = "worker"
    QUEEN = "queen"
    RESERVE = "reserve"


class CommunicationLink(str, Enum):
    OPERATOR = "operator"
    MESH = "mesh"
    NONE = "none"


EnumT = TypeVar("EnumT", bound=Enum)


@dataclass(frozen=True)
class FleetConfiguration:
    """Provisional fleet composition mirrored from the active frontend."""

    drone_count: int = 7
    search_zone_count: int = 6
    reserve_drone_count: int = 1

    def __post_init__(self) -> None:
        if self.drone_count < 1:
            raise ValueError("drone_count must be positive")
        if self.search_zone_count < 1:
            raise ValueError("search_zone_count must be positive")
        if not 0 <= self.reserve_drone_count < self.drone_count:
            raise ValueError("reserve_drone_count must be less than drone_count")


@dataclass
class DroneState:
    """Canonical drone state with raw SOC and optional battery energy telemetry."""

    drone_id: str
    position: tuple[int, int] = LAUNCHPAD
    home_position: tuple[int, int] = LAUNCHPAD
    battery_percentage: float = 100.0
    soc: float = 1.0
    nominal_capacity_wh: float | None = None
    effective_capacity_wh: float | None = None
    available_energy_wh: float | None = None
    battery_health: float = 1.0
    temperature_c: float | None = None
    status: DroneStatus = DroneStatus.IDLE
    role: DroneRole = DroneRole.WORKER
    assigned_zone: int | None = None
    assigned_work_ids: list[str] = field(default_factory=list)
    pending_work_queue: list[str] = field(default_factory=list)
    communication_link: CommunicationLink = CommunicationLink.NONE
    communication_group: int = 0
    operational: bool = True
    flight_controller_healthy: bool = True
    pending_workload: int = 0
    reverse_sweep: bool = False
    queen_leadership_epoch: int = 0
    last_heartbeat: int = 0
    heartbeat_interval: int = 1
    completed_work_ids: list[str] = field(default_factory=list)
    visited_cell_ids: set[int] = field(default_factory=set)
    sensor_coverage_cell_ids: set[int] = field(default_factory=set)
    landing_location: tuple[int, int] | None = None
    battery_at_landing: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.drone_id, str) or not self.drone_id:
            raise ValueError("drone_id is required")
        self.status = _coerce_enum(self.status, DroneStatus, "status")
        self.role = _coerce_enum(self.role, DroneRole, "role")
        self.communication_link = _coerce_enum(
            self.communication_link,
            CommunicationLink,
            "communication_link",
        )
        _validate_position(self.position, "position")
        _validate_position(self.home_position, "home_position")
        _validate_finite_range(self.battery_percentage, 0.0, 100.0, "battery_percentage")
        _validate_finite_range(self.soc, 0.0, 1.0, "soc")
        if not math.isclose(self.battery_percentage, self.soc * 100.0, abs_tol=0.011):
            raise ValueError("battery_percentage must equal soc * 100")
        _validate_finite_range(self.battery_health, 0.0, 1.0, "battery_health")
        _validate_optional_non_negative(self.nominal_capacity_wh, "nominal_capacity_wh")
        _validate_optional_non_negative(self.effective_capacity_wh, "effective_capacity_wh")
        _validate_optional_non_negative(self.available_energy_wh, "available_energy_wh")
        if self.temperature_c is not None and not math.isfinite(self.temperature_c):
            raise ValueError("temperature_c must be finite when provided")
        if (
            isinstance(self.communication_group, bool)
            or not isinstance(self.communication_group, int)
            or self.communication_group < 0
        ):
            raise ValueError("communication_group must be non-negative")
        if self.assigned_zone is not None and (
            isinstance(self.assigned_zone, bool)
            or not isinstance(self.assigned_zone, int)
            or not 0 <= self.assigned_zone < FleetConfiguration().search_zone_count
        ):
            raise ValueError("assigned_zone must be one of the six frontend zones")
        if (
            isinstance(self.pending_workload, bool)
            or not isinstance(self.pending_workload, int)
            or self.pending_workload < 0
        ):
            raise ValueError("pending_workload must be non-negative")
        if (
            isinstance(self.queen_leadership_epoch, bool)
            or not isinstance(self.queen_leadership_epoch, int)
            or self.queen_leadership_epoch < 0
        ):
            raise ValueError("queen_leadership_epoch must be non-negative")
        if (
            isinstance(self.last_heartbeat, bool)
            or not isinstance(self.last_heartbeat, int)
            or isinstance(self.heartbeat_interval, bool)
            or not isinstance(self.heartbeat_interval, int)
            or self.last_heartbeat < 0
            or self.heartbeat_interval < 1
        ):
            raise ValueError("heartbeat values are invalid")
        if not isinstance(self.reverse_sweep, bool):
            raise ValueError("reverse_sweep must be a boolean")
        if self.role is DroneRole.QUEEN and self.status is DroneStatus.FAILED:
            raise ValueError("a failed drone cannot be Queen")
        _validate_cell_ids(self.visited_cell_ids, "visited_cell_ids")
        _validate_cell_ids(self.sensor_coverage_cell_ids, "sensor_coverage_cell_ids")

    @property
    def is_queen(self) -> bool:
        return self.role is DroneRole.QUEEN

    @property
    def available(self) -> bool:
        return (
            self.operational
            and self.flight_controller_healthy
            and self.communication_link is not CommunicationLink.NONE
            and self.status not in {DroneStatus.FAILED, DroneStatus.DISCONNECTED}
        )

    @classmethod
    def from_battery_record(
        cls,
        record: Mapping[str, object],
        *,
        drone_id: str | None = None,
        position: tuple[int, int] = LAUNCHPAD,
        home_position: tuple[int, int] = LAUNCHPAD,
        status: DroneStatus = DroneStatus.IDLE,
        role: DroneRole = DroneRole.WORKER,
        communication_link: CommunicationLink = CommunicationLink.NONE,
        assigned_zone: int | None = None,
        communication_group: int = 0,
        operational: bool = True,
        flight_controller_healthy: bool = True,
        pending_workload: int = 0,
        queen_leadership_epoch: int = 0,
        last_heartbeat: int = 0,
        heartbeat_interval: int = 1,
        reverse_sweep: bool = False,
    ) -> "DroneState":
        """Create state from one corrected ``export_battery`` telemetry record.

        The exporter also emits ``spec`` metadata duplicating nominal capacity and
        health. The canonical fields are populated from the top-level telemetry
        values; no energy or reserve calculation is performed here.
        """

        if not isinstance(record, Mapping):
            raise ValueError("battery record must be a mapping")
        required = (
            "id",
            "battery_pct",
            "soc",
            "capacity_wh",
            "health",
            "temperature_c",
            "effective_capacity_wh",
            "available_energy_wh",
        )
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"battery record is missing: {', '.join(missing)}")
        record_id = record["id"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("battery record id must be a non-empty string")
        if drone_id is None:
            drone_id = record_id
        elif record_id != drone_id:
            raise ValueError("drone_id does not match battery record id")
        battery_percentage = _record_number(record, "battery_pct")
        soc = _record_number(record, "soc")
        nominal_capacity = _record_number(record, "capacity_wh")
        health = _record_number(record, "health")
        temperature = _record_number(record, "temperature_c")
        effective_capacity = _record_number(record, "effective_capacity_wh")
        available_energy = _record_number(record, "available_energy_wh")
        _validate_range(battery_percentage, 0.0, 100.0, "battery_pct")
        _validate_range(soc, 0.0, 1.0, "soc")
        _validate_range(health, 0.0, 1.0, "health")
        _validate_non_negative(nominal_capacity, "capacity_wh")
        _validate_non_negative(effective_capacity, "effective_capacity_wh")
        _validate_non_negative(available_energy, "available_energy_wh")
        return cls(
            drone_id=drone_id,
            position=position,
            home_position=home_position,
            battery_percentage=battery_percentage,
            soc=soc,
            nominal_capacity_wh=nominal_capacity,
            effective_capacity_wh=effective_capacity,
            available_energy_wh=available_energy,
            battery_health=health,
            temperature_c=temperature,
            status=status,
            role=role,
            assigned_zone=assigned_zone,
            communication_link=communication_link,
            communication_group=communication_group,
            operational=operational,
            flight_controller_healthy=flight_controller_healthy,
            pending_workload=pending_workload,
            queen_leadership_epoch=queen_leadership_epoch,
            last_heartbeat=last_heartbeat,
            heartbeat_interval=heartbeat_interval,
            reverse_sweep=reverse_sweep,
        )

    def distance_to_coordination_point(self, point: tuple[int, int] = LAUNCHPAD) -> int:
        return hex_distance(self.position, point)

    def to_queen_state(self, coordination_point: tuple[int, int] = LAUNCHPAD):
        """Convert to the existing Queen algorithm's input type lazily."""

        from app.coordination.queen.drone import DroneState as QueenDroneState

        return QueenDroneState(
            drone_id=self.drone_id,
            battery_percentage=self.battery_percentage,
            position=(float(self.position[0]), float(self.position[1])),
            distance_to_coordination_point=float(
                self.distance_to_coordination_point(coordination_point)
            ),
            pending_workload=self.pending_workload,
            operational=self.operational,
            flight_controller_healthy=self.flight_controller_healthy,
            can_communicate=self.communication_link is not CommunicationLink.NONE,
            is_queen=self.is_queen,
            completed_task_ids=list(self.completed_work_ids),
            assigned_task_ids=list(self.assigned_work_ids),
            last_heartbeat=self.last_heartbeat,
        )


def _validate_position(position: tuple[int, int], field_name: str) -> None:
    if (
        not isinstance(position, tuple)
        or len(position) != 2
        or not is_valid_coordinate(*position)
    ):
        raise ValueError(f"{field_name} must be a valid (col, row) tuple")


def _coerce_enum(
    value: object,
    enum_type: type[EnumT],
    field_name: str,
) -> EnumT:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(member.value for member in enum_type)
        raise ValueError(f"{field_name} must be one of: {allowed}") from exc


def _validate_finite_range(value: float, minimum: float, maximum: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    if not minimum <= value <= maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")


def _validate_optional_non_negative(value: float | None, field_name: str) -> None:
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be finite and non-negative")


def _record_number(record: Mapping[str, object], field_name: str) -> float:
    value = record[field_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return float(value)


def _validate_range(value: float, minimum: float, maximum: float, field_name: str) -> None:
    if not minimum <= value <= maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}")


def _validate_non_negative(value: float, field_name: str) -> None:
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative")


def _validate_cell_ids(cell_ids: Iterable[int], field_name: str) -> None:
    if any(cell_id not in SEARCHABLE_CELLS for cell_id in cell_ids):
        raise ValueError(f"{field_name} contains a non-searchable cell ID")
