from __future__ import annotations

from dataclasses import dataclass

SCENARIOS = ("earthquake", "cyclone", "flood")
MODES = ("centralized", "decentralized", "hybrid")


@dataclass(frozen=True)
class BenchmarkConfig:
    scenario_ids: tuple[str, ...] = SCENARIOS
    coordination_modes: tuple[str, ...] = MODES
    max_ticks: int = 500
    repetitions: int = 3
    failure_repetitions: int = 1
    seed: int = 1
    include_failure_experiments: bool = True
    failure_tick: int = 20
    controller_recovery_tick: int = 40
    queen_failure_tick: int = 30

    def __post_init__(self) -> None:
        if not self.scenario_ids or len(set(self.scenario_ids)) != len(self.scenario_ids):
            raise ValueError("scenario_ids must be a non-empty unique sequence")
        if any(scenario not in SCENARIOS for scenario in self.scenario_ids):
            raise ValueError(f"scenario_ids must be selected from {SCENARIOS}")
        if not self.coordination_modes or len(set(self.coordination_modes)) != len(self.coordination_modes):
            raise ValueError("coordination_modes must be a non-empty unique sequence")
        if any(mode not in MODES for mode in self.coordination_modes):
            raise ValueError(f"coordination_modes must be selected from {MODES}")
        if isinstance(self.max_ticks, bool) or not 1 <= self.max_ticks <= 1000:
            raise ValueError("max_ticks must be between 1 and 1000")
        if isinstance(self.repetitions, bool) or self.repetitions < 1:
            raise ValueError("repetitions must be positive")
        if (
            isinstance(self.failure_repetitions, bool)
            or self.failure_repetitions < 1
        ):
            raise ValueError("failure_repetitions must be positive")
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.include_failure_experiments:
            if not (
                1 <= self.failure_tick < self.queen_failure_tick
                < self.controller_recovery_tick <= self.max_ticks
            ):
                raise ValueError(
                    "failure ticks must satisfy 1 <= failure_tick < "
                    "queen_failure_tick < controller_recovery_tick <= max_ticks"
                )