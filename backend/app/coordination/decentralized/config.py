from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DecentralizedConfig:
    priority_weight: float = 0.5
    distance_weight: float = 0.3
    battery_weight: float = 0.2
    peer_range: int = 12
    heartbeat_timeout: int = 3
    packet_loss_rate: float = 0.0
    message_delay: int = 0
    random_seed: int = 7

    def __post_init__(self) -> None:
        weights = (self.priority_weight, self.distance_weight, self.battery_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("task-selection weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
            raise ValueError("task-selection weights must sum to 1")
        if self.peer_range < 1 or self.heartbeat_timeout < 1:
            raise ValueError("peer_range and heartbeat_timeout must be positive")
        if not 0 <= self.packet_loss_rate <= 1:
            raise ValueError("packet_loss_rate must be between 0 and 1")
        if self.message_delay < 0:
            raise ValueError("message_delay must be non-negative")
