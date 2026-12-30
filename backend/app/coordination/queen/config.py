"""Configuration for the independent Queen Bee prototype."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AlgorithmConfig:
    battery_weight: float = 0.45
    distance_weight: float = 0.30
    workload_weight: float = 0.25
    minimum_queen_battery: float = 25.0
    maximum_reference_distance: float = 100.0
    maximum_workload: float = 10.0
    heartbeat_timeout: int = 3
    packet_loss_rate: float = 0.0
    communication_delay_steps: int = 0

    def __post_init__(self) -> None:
        weights = (self.battery_weight, self.distance_weight, self.workload_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("Queen selection weights must be non-negative and sum to 1")
        if (
            not math.isfinite(self.minimum_queen_battery)
            or not math.isfinite(self.maximum_reference_distance)
            or self.minimum_queen_battery < 0
            or self.minimum_queen_battery > 100
            or self.maximum_reference_distance < 0
        ):
            raise ValueError("Distance and battery limits cannot be negative")
        if (
            not math.isfinite(self.maximum_workload)
            or self.maximum_workload < 0
            or self.heartbeat_timeout < 1
            or self.communication_delay_steps < 0
            or not 0 <= self.packet_loss_rate <= 1
        ):
            raise ValueError("Workload and heartbeat limits are invalid")
