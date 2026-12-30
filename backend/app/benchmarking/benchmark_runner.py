from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from app.coordination.centralized import CentralizedCoordinator
from app.coordination.decentralized import DecentralizedCoordinator
from app.coordination.decentralized.config import DecentralizedConfig
from app.coordination.hybrid import HybridCoordinator
from app.coordination.hybrid.config import HybridConfig
from app.mission.state_manager import CoordinationMode
from app.simulation.dataset_mapping import map_scenario_to_canonical
from app.simulation.hex_engine import HexSimulationEngine
from app.simulation.loader import ScenarioLoader

from .comparison_metrics import (
    THRESHOLDS,
    aggregate_failure_rows,
    aggregate_rows,
    best_modes,
    build_comparison_row,
)
from .experiment_config import BenchmarkConfig


class BenchmarkRunner:
    """Runs fresh canonical simulations and compares their recorded metrics."""

    def __init__(
        self,
        config: BenchmarkConfig | None = None,
        *,
        loader: ScenarioLoader | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or BenchmarkConfig()
        self.loader = loader or ScenarioLoader()
        self.progress = progress

    def run(self) -> dict[str, Any]:
        scenario_by_id = {
            scenario.scenario_id: scenario for scenario in self.loader.load_all()
        }
        baseline_runs = []
        failure_runs = []
        baseline_index = 0
        baseline_total = (
            len(self.config.scenario_ids)
            * len(self.config.coordination_modes)
            * self.config.repetitions
        )
        for scenario_id in self.config.scenario_ids:
            source_scenario = scenario_by_id[scenario_id]
            for mode in self.config.coordination_modes:
                for repetition in range(1, self.config.repetitions + 1):
                    baseline_index += 1
                    seed = self.config.seed + repetition - 1
                    self._emit(
                        f"Baseline {baseline_index}/{baseline_total}: "
                        f"{scenario_id}/{mode}, repetition {repetition} started."
                    )
                    baseline_runs.append(
                        self._run_experiment(
                            source_scenario,
                            mode=mode,
                            repetition=repetition,
                            seed=seed,
                            experiment_type="baseline",
                        )
                    )
                    self._emit(
                        f"Baseline {baseline_index}/{baseline_total}: "
                        f"{scenario_id}/{mode}, repetition {repetition} complete."
                    )
                if self.config.include_failure_experiments:
                    for repetition in range(
                        1,
                        self.config.failure_repetitions + 1,
                    ):
                        seed = self.config.seed + repetition - 1
                        failure_runs.extend(
                            self._run_failure_group(
                                source_scenario,
                                mode=mode,
                                repetition=repetition,
                                seed=seed,
                            )
                        )
        baseline_rows = [build_comparison_row(run) for run in baseline_runs]
        failure_rows = [
            _failure_comparison_row(run)
            for run in failure_runs
        ]
        return {
            "schema_version": 1,
            "benchmark_config": asdict(self.config),
            "metric_definitions": {
                "coverage_percentage": "Canonical covered searchable cells / mission searchable cells * 100.",
                "completion_ticks": "Engine ticks at first snapshot whose mission status is completed; null if unfinished.",
                "ticks_to_coverage_threshold": "First engine tick at or above the threshold; null if not reached.",
                "total_distance_travelled_hex": "Sum of canonical hex-step distances; not metres.",
                "energy_consumption": "Existing measured battery percentage reduction converted using the existing battery capacity.",
                "repetitions": "Deterministic in-process simulations; matching repeats are identical reruns, not independent samples.",
                "communication": "Simulated coordinator/network events; not physical radio measurements.",
            },
            "baseline_runs": baseline_runs,
            "baseline_comparison": {
                "runs": baseline_rows,
                "by_scenario_mode": aggregate_rows(
                    baseline_rows,
                    keys=("scenario", "mode"),
                ),
                "overall_by_mode": aggregate_rows(
                    baseline_rows,
                    keys=("mode",),
                ),
                "best_by_scenario": {
                    scenario: best_modes(baseline_rows, scope=scenario)
                    for scenario in self.config.scenario_ids
                },
                "best_overall": best_modes(baseline_rows, scope="overall"),
            },
            "failure_runs": failure_runs,
            "failure_comparison": {
                "runs": failure_rows,
                "by_scenario_experiment_mode": aggregate_failure_rows(failure_rows),
                "unsupported_equivalences": [
                    "Controller-loss semantics are available only in Hybrid; no equivalent controller-disconnect operation exists in Centralized or Decentralized.",
                    "Queen failure and Queen succession are Hybrid-specific.",
                ],
            },
        }

    def _run_experiment(
        self,
        source_scenario: Any,
        *,
        mode: str,
        repetition: int,
        seed: int,
        experiment_type: str,
    ) -> dict[str, Any]:
        mapped = map_scenario_to_canonical(source_scenario)
        mission_id = f"benchmark-{experiment_type}-{source_scenario.scenario_id}-{mode}-{repetition}"
        engine = HexSimulationEngine(
            mapped,
            coordination_mode=CoordinationMode(mode),
            mission_id=mission_id,
        )
        if mode == "centralized":
            coordinator = CentralizedCoordinator(engine)
        elif mode == "decentralized":
            coordinator = DecentralizedCoordinator(
                engine,
                DecentralizedConfig(random_seed=seed),
            )
        else:
            coordinator = HybridCoordinator(engine, HybridConfig(random_seed=seed))
        coordinator.allocate()
        threshold_ticks: dict[str, int | None] = {
            str(threshold): None for threshold in THRESHOLDS
        }
        _record_thresholds(coordinator.snapshot(), engine.tick, threshold_ticks)
        for _ in range(self.config.max_ticks):
            snapshot = coordinator.advance(1)
            _record_thresholds(snapshot, engine.tick, threshold_ticks)
            if snapshot["engine"]["status"] == "completed":
                break
        snapshot = coordinator.snapshot()
        return {
            "experiment_id": mission_id,
            "experiment_type": experiment_type,
            "config": {
                "scenario_id": source_scenario.scenario_id,
                "scenario_seed": source_scenario.seed,
                "coordination_mode": mode,
                "coordination_seed": seed,
                "repetition": repetition,
                "max_ticks": self.config.max_ticks,
                "initial_drone_configuration": [
                    {
                        "drone_id": drone.drone_id,
                        "position": [drone.x, drone.y],
                        "initial_status": drone.initial_status,
                        "battery_percentage": 100.0,
                    }
                    for drone in mapped.drones
                ],
                "operational_base": list(engine.operational_base),
                "searchable_cell_denominator": engine.searchable_cell_count,
            },
            "metrics": snapshot["engine"]["performance_metrics"],
            "threshold_ticks": threshold_ticks,
            "final_state": {
                "tick": snapshot["engine"]["tick"],
                "coverage_percentage": snapshot["engine"]["coverage"]["percentage"],
                "mission_status": snapshot["engine"]["status"],
                "operating_state": snapshot.get("operating_state"),
                "controller_connected": snapshot.get("controller_connected"),
                "queen_id": snapshot.get("queen", {}).get("drone_id"),
                "leadership_epoch": snapshot.get("leadership_epoch"),
                "drones": {
                    drone_id: {
                        "position": drone["position"],
                        "status": drone["status"],
                        "battery_percentage": drone["battery_percentage"],
                    }
                    for drone_id, drone in snapshot["engine"]["drones"].items()
                },
            },
        }

    def _run_failure_group(
        self,
        source_scenario: Any,
        *,
        mode: str,
        repetition: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        kinds = ["drone_failure"] if mode != "hybrid" else [
            "controller_loss",
            "temporary_controller_interruption",
            "drone_failure",
            "queen_failure_and_controller_recovery",
        ]
        runs = []
        for kind in kinds:
            self._emit(
                f"Failure experiment: {source_scenario.scenario_id}/{mode}/"
                f"{kind}, repetition {repetition} started."
            )
            mapped = map_scenario_to_canonical(source_scenario)
            experiment_id = (
                f"benchmark-failure-{kind}-{source_scenario.scenario_id}-"
                f"{mode}-{repetition}"
            )
            engine = HexSimulationEngine(
                mapped,
                coordination_mode=CoordinationMode(mode),
                mission_id=experiment_id,
            )
            if mode == "centralized":
                coordinator = CentralizedCoordinator(engine)
            elif mode == "decentralized":
                coordinator = DecentralizedCoordinator(
                    engine,
                    DecentralizedConfig(random_seed=seed),
                )
            else:
                coordinator = HybridCoordinator(engine, HybridConfig(random_seed=seed))
            coordinator.allocate()
            target_drone = sorted(engine.get_state()["drones"])[0]
            queen_failure_tick = (
                self.config.queen_failure_tick
                if kind == "queen_failure_and_controller_recovery"
                else None
            )
            recovery_tick = (
                self.config.controller_recovery_tick
                if kind in {
                    "temporary_controller_interruption",
                    "queen_failure_and_controller_recovery",
                }
                else None
            )
            failure_event = None
            controller_loss_event = None
            recovery_event = None
            coverage_before = None
            task_snapshot_before = None
            reassignment_before = None
            execution_error = None
            failure_tick = (
                self.config.queen_failure_tick
                if kind == "queen_failure_and_controller_recovery"
                else self.config.failure_tick
            )
            controller_loss_tick = (
                self.config.failure_tick
                if kind in {
                    "controller_loss",
                    "temporary_controller_interruption",
                    "queen_failure_and_controller_recovery",
                }
                else None
            )

            for _ in range(self.config.max_ticks):
                try:
                    snapshot = coordinator.advance(1)
                except RecursionError as exc:
                    execution_error = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "tick": engine.tick,
                    }
                    break
                tick = engine.tick
                if (
                    tick == controller_loss_tick
                    and kind == "queen_failure_and_controller_recovery"
                ):
                    snapshot = coordinator.controller_disconnected()
                    controller_loss_event = {
                        "tick": tick,
                        "coverage_percentage": snapshot["engine"]["coverage"]["percentage"],
                        "queen_id": snapshot["engine"]["queen"]["drone_id"],
                    }
                if tick == failure_tick and kind != "queen_failure_and_controller_recovery":
                    before = coordinator.snapshot()["engine"]
                    coverage_before = before["coverage"]["percentage"]
                    task_snapshot_before = _task_statuses(before)
                    reassignment_before = before["performance_metrics"]["coordination"][
                        "task_reassignment_count"
                    ]
                    if kind in {
                        "controller_loss",
                        "temporary_controller_interruption",
                    }:
                        snapshot = coordinator.controller_disconnected()
                        controller_loss_event = {
                            "tick": tick,
                            "coverage_percentage": snapshot["engine"]["coverage"]["percentage"],
                            "queen_id": snapshot["engine"]["queen"]["drone_id"],
                        }
                    else:
                        snapshot = coordinator.recover([target_drone])
                    failure_event = _failure_event_snapshot(
                        kind,
                        tick,
                        snapshot["engine"],
                        target_drone=(
                            None
                            if kind in {
                                "controller_loss",
                                "temporary_controller_interruption",
                            }
                            else target_drone
                        ),
                        metrics_before=before["performance_metrics"],
                    )
                    if kind == "drone_failure":
                        recovery_event = {
                            "tick": tick,
                            "coverage_percentage": snapshot["engine"]["coverage"]["percentage"],
                            "mission_status": snapshot["engine"]["status"],
                            "task_statuses": _task_statuses(snapshot["engine"]),
                        }
                if (
                    kind == "queen_failure_and_controller_recovery"
                    and tick == queen_failure_tick
                ):
                    before_queen_failure = coordinator.snapshot()["engine"]
                    coverage_before = before_queen_failure["coverage"]["percentage"]
                    task_snapshot_before = _task_statuses(before_queen_failure)
                    reassignment_before = before_queen_failure[
                        "performance_metrics"
                    ]["coordination"]["task_reassignment_count"]
                    queen_id = snapshot["engine"]["queen"]["drone_id"]
                    if queen_id is not None:
                        snapshot = coordinator.recover([queen_id])
                        failure_event = _failure_event_snapshot(
                            kind,
                            tick,
                            snapshot["engine"],
                            target_drone=queen_id,
                            metrics_before=before_queen_failure["performance_metrics"],
                        )
                if tick == recovery_tick:
                    snapshot = coordinator.controller_reconnected()
                    recovered_engine = snapshot["engine"]
                    recovery_event = {
                        "tick": tick,
                        "coverage_percentage": recovered_engine["coverage"]["percentage"],
                        "mission_status": recovered_engine["status"],
                        "task_statuses": _task_statuses(recovered_engine),
                    }
                if snapshot["engine"]["status"] == "completed":
                    break

            final = coordinator.snapshot()["engine"]
            before_tasks = task_snapshot_before or {}
            after_tasks = _task_statuses(final)
            reassignment_after = final["performance_metrics"]["coordination"][
                "task_reassignment_count"
            ]
            failure_metrics = {
                "experiment_status": (
                    "error"
                    if execution_error
                    else "completed"
                    if final["status"] == "completed"
                    else "tick_budget_reached"
                ),
                "execution_error": execution_error,
                "failure_tick": failure_tick,
                "failure_injected": failure_event is not None,
                "failure_not_injected_reason": (
                    None if failure_event is not None
                    else "Simulation completed before the configured event or no Queen was elected."
                ),
                "recovery_tick": recovery_event["tick"] if recovery_event else None,
                "coverage_before_failure_percentage": coverage_before,
                "coverage_after_recovery_percentage": (
                    recovery_event["coverage_percentage"] if recovery_event else None
                ),
                "coverage_at_end_percentage": final["coverage"]["percentage"],
                "tasks_before_failure": before_tasks,
                "tasks_after_failure": after_tasks,
                "completed_tasks_preserved": sum(
                    status == "completed"
                    and before_tasks.get(task_id) == "completed"
                    for task_id, status in after_tasks.items()
                ) if failure_event is not None else None,
                "task_reassignments_after_failure": (
                    reassignment_after - reassignment_before
                    if reassignment_before is not None
                    else None
                ),
                "mission_completion_status": final["status"],
                "available_drones_at_end": final["performance_metrics"]["drone"][
                    "operational_drones"
                ],
                "failure_event": failure_event,
                "controller_loss_event": controller_loss_event,
                "recovery_event": recovery_event,
            }
            runs.append({
                "experiment_id": experiment_id,
                "experiment_type": "failure_injection",
                "failure_type": kind,
                "config": {
                    "scenario_id": source_scenario.scenario_id,
                    "scenario_seed": source_scenario.seed,
                    "coordination_mode": mode,
                    "coordination_seed": seed,
                    "repetition": repetition,
                    "max_ticks": self.config.max_ticks,
                    "failure_repetitions": self.config.failure_repetitions,
                    "failure_tick": failure_tick,
                    "controller_loss_tick": controller_loss_tick,
                    "queen_failure_tick": queen_failure_tick,
                    "recovery_tick": recovery_tick,
                    "target_drone_id": (
                        target_drone if kind == "drone_failure" else None
                    ),
                },
                "metrics": final["performance_metrics"],
                "failure_metrics": failure_metrics,
                "execution_error": execution_error,
            })
            self._emit(
                f"Failure experiment: {source_scenario.scenario_id}/{mode}/"
                f"{kind}, status {failure_metrics['experiment_status']}."
            )
        return runs

    def _emit(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)


def _record_thresholds(
    snapshot: dict[str, Any],
    tick: int,
    reached: dict[str, int | None],
) -> None:
    coverage = snapshot["engine"]["coverage"]["percentage"]
    for threshold in THRESHOLDS:
        key = str(threshold)
        if reached[key] is None and coverage >= threshold:
            reached[key] = tick


def _task_statuses(engine_state: dict[str, Any]) -> dict[str, str]:
    return {
        task_id: task["status"]
        for task_id, task in sorted(engine_state["tasks"].items())
    }


def _failure_event_snapshot(
    kind: str,
    tick: int,
    engine_state: dict[str, Any],
    *,
    target_drone: str | None,
    metrics_before: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": kind,
        "tick": tick,
        "target_drone_id": target_drone,
        "coverage_before_percentage": metrics_before["mission"]["coverage_percentage"],
        "coverage_after_percentage": engine_state["coverage"]["percentage"],
        "task_reassignment_count_before": metrics_before["coordination"][
            "task_reassignment_count"
        ],
        "task_reassignment_count_after": engine_state["performance_metrics"][
            "coordination"
        ]["task_reassignment_count"],
        "mission_status_after": engine_state["status"],
        "operational_drones_after": engine_state["performance_metrics"]["drone"][
            "operational_drones"
        ],
        "task_statuses_after": _task_statuses(engine_state),
    }


def _failure_comparison_row(run: dict[str, Any]) -> dict[str, Any]:
    metrics = run["failure_metrics"]
    return {
        "experiment_id": run["experiment_id"],
        "scenario": run["config"]["scenario_id"],
        "mode": run["config"]["coordination_mode"],
        "failure_type": run["failure_type"],
        "experiment_status": metrics["experiment_status"],
        "execution_error": (
            metrics["execution_error"]["type"]
            if metrics["execution_error"]
            else None
        ),
        "repetition": run["config"]["repetition"],
        "seed": run["config"]["coordination_seed"],
        "failure_tick": metrics["failure_tick"],
        "failure_injected": metrics["failure_injected"],
        "failure_not_injected_reason": metrics["failure_not_injected_reason"],
        "recovery_tick": metrics["recovery_tick"],
        "recovery_duration_ticks": (
            metrics["recovery_tick"] - metrics["failure_tick"]
            if metrics["recovery_tick"] is not None
            else None
        ),
        "coverage_before_failure_percentage": (
            metrics["coverage_before_failure_percentage"]
        ),
        "coverage_after_recovery_percentage": (
            metrics["coverage_after_recovery_percentage"]
        ),
        "coverage_at_end_percentage": metrics["coverage_at_end_percentage"],
        "completed_tasks_preserved": metrics["completed_tasks_preserved"],
        "task_reassignments_after_failure": (
            metrics["task_reassignments_after_failure"]
        ),
        "mission_completion_status": metrics["mission_completion_status"],
        "available_drones_at_end": metrics["available_drones_at_end"],
    }