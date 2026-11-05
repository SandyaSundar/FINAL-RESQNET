"""Drone state shared by the independent algorithms."""

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple


@dataclass
class DroneState:
    drone_id: str
    battery_percentage: float
    position: Tuple[float, float]
    distance_to_coordination_point: float
    pending_workload: int = 0
    operational: bool = True
    flight_controller_healthy: bool = True
    can_communicate: bool = True
    is_queen: bool = False
    completed_task_ids: list[str] = field(default_factory=list)
    assigned_task_ids: list[str] = field(default_factory=list)
    last_heartbeat: int = 0

    def __post_init__(self) -> None:
        if not self.drone_id:
            raise ValueError("drone_id is required")
        if not isinstance(self.position, tuple) or len(self.position) != 2:
            raise ValueError("position must be a two-dimensional tuple")
        try:
            battery = float(self.battery_percentage)
            distance = float(self.distance_to_coordination_point)
        except (TypeError, ValueError) as exc:
            raise ValueError("battery and distance must be numeric") from exc
        if not math.isfinite(battery) or not 0.0 <= battery <= 100.0:
            raise ValueError("battery_percentage must be finite and between 0 and 100")
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("distance_to_coordination_point must be finite and non-negative")
        if isinstance(self.pending_workload, bool):
            raise ValueError("pending_workload must be a non-negative integer")
        try:
            workload = int(self.pending_workload)
        except (TypeError, ValueError) as exc:
            raise ValueError("pending_workload must be a non-negative integer") from exc
        if workload != self.pending_workload or workload < 0:
            raise ValueError("pending_workload must be a non-negative integer")
        if not isinstance(self.last_heartbeat, int) or self.last_heartbeat < 0:
            raise ValueError("last_heartbeat must be a non-negative integer")
        for coordinate in self.position:
            if not isinstance(coordinate, (int, float)) or not math.isfinite(coordinate):
                raise ValueError("position coordinates must be finite numbers")
        self.battery_percentage = battery
        self.distance_to_coordination_point = distance
        self.pending_workload = workload

    @property
    def available(self) -> bool:
        return (
            self.operational
            and self.flight_controller_healthy
            and self.can_communicate
        )
