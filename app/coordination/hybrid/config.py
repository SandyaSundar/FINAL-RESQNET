from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class HybridConfig:
    battery_weight: float = 0.60
    distance_weight: float = 0.40
    workload_weight: float = 0.0
    minimum_queen_battery: float = 25.0
    heartbeat_timeout: int = 3
    peer_range: int = 12
    packet_loss_rate: float = 0.0
    message_delay: int = 0
    random_seed: int = 17
    sector_count: int = 6

    def __post_init__(self) -> None:
        weights = (self.battery_weight, self.distance_weight, self.workload_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("hybrid weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
            raise ValueError("hybrid weights must sum to 1")
        if not 0 <= self.minimum_queen_battery <= 100:
            raise ValueError("minimum_queen_battery must be between 0 and 100")
        if self.heartbeat_timeout < 1 or self.peer_range < 1:
            raise ValueError("heartbeat_timeout and peer_range must be positive")
        if not 0 <= self.packet_loss_rate <= 1 or self.message_delay < 0:
            raise ValueError("network configuration is invalid")
        if self.sector_count < 2:
            raise ValueError("sector_count must be at least 2")
