"""Eligibility and transparent Queen candidate scoring."""

from dataclasses import dataclass
from .config import AlgorithmConfig
from .drone import DroneState


@dataclass(frozen=True)
class CandidateScore:
    drone_id: str
    battery_score: float
    distance_score: float
    workload_score: float
    total_score: float


def _safe_ratio(value: float, maximum: float) -> float:
    return 0.0 if maximum <= 0 else value / maximum


def battery_score(drone: DroneState) -> float:
    return max(0.0, min(1.0, drone.battery_percentage / 100.0))


def distance_score(drone: DroneState, config: AlgorithmConfig) -> float:
    if config.maximum_reference_distance <= 0:
        return 1.0 if drone.distance_to_coordination_point <= 0 else 0.0
    return 1.0 - min(
        _safe_ratio(drone.distance_to_coordination_point, config.maximum_reference_distance),
        1.0,
    )


def workload_score(drone: DroneState, config: AlgorithmConfig) -> float:
    if config.maximum_workload <= 0:
        return 1.0 if drone.pending_workload == 0 else 0.0
    return 1.0 - min(_safe_ratio(drone.pending_workload, config.maximum_workload), 1.0)


def eligible_candidates(
    drones: list[DroneState], config: AlgorithmConfig, excluded_ids: set[str] | None = None
) -> list[DroneState]:
    excluded = excluded_ids or set()
    return sorted(
        (
            drone
            for drone in drones
            if drone.drone_id not in excluded
            and drone.available
            and drone.battery_percentage >= config.minimum_queen_battery
        ),
        key=lambda drone: drone.drone_id,
    )


def score_candidate(drone: DroneState, config: AlgorithmConfig) -> CandidateScore:
    b = battery_score(drone)
    d = distance_score(drone, config)
    w = workload_score(drone, config)
    return CandidateScore(
        drone.drone_id,
        b,
        d,
        w,
        config.battery_weight * b + config.distance_weight * d + config.workload_weight * w,
    )
