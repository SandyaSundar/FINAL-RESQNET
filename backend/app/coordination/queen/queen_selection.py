"""Deterministic selection from eligible Worker Bees."""

from .config import AlgorithmConfig
from .drone import DroneState
from .candidate_scoring import CandidateScore, eligible_candidates, score_candidate


def rank_candidates(
    drones: list[DroneState], config: AlgorithmConfig, excluded_ids: set[str] | None = None
) -> list[CandidateScore]:
    candidates = eligible_candidates(drones, config, excluded_ids)
    return sorted(
        (score_candidate(drone, config) for drone in candidates),
        key=lambda item: (-item.total_score, item.drone_id),
    )


def select_queen(
    drones: list[DroneState], config: AlgorithmConfig, excluded_ids: set[str] | None = None
) -> tuple[CandidateScore | None, list[CandidateScore]]:
    ranked = rank_candidates(drones, config, excluded_ids)
    return (ranked[0] if ranked else None), ranked
