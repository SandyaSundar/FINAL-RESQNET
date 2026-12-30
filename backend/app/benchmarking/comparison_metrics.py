from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

METRIC_DIRECTIONS = {
    "coverage_percentage": "maximize",
    "completed_tasks": "maximize",
    "remaining_tasks": "minimize",
    "completion_ticks": "minimize",
    "ticks_to_50_percent": "minimize",
    "ticks_to_75_percent": "minimize",
    "ticks_to_90_percent": "minimize",
    "ticks_to_100_percent": "minimize",
    "total_movement_steps": "minimize",
    "total_distance_travelled_hex": "minimize",
    "movement_steps_per_operational_drone": "minimize",
    "total_estimated_energy_consumed_wh": "minimize",
    "average_remaining_battery_percentage": "maximize",
    "average_battery_at_landing_percentage": "maximize",
    "duplicate_active_task_ownership_count": "minimize",
    "task_reassignment_count": "minimize",
    "coordination_mode_transitions": "minimize",
    "controller_communication_failures": "architecture_specific",
    "successful_controller_recoveries": "architecture_specific",
    "queen_elections": "architecture_specific",
    "queen_succession_count": "architecture_specific",
    "decentralized_fallback_activations": "architecture_specific",
}

THRESHOLDS = (50, 75, 90, 100)


def build_comparison_row(run: dict[str, Any]) -> dict[str, Any]:
    metrics = run["metrics"]
    mission = metrics["mission"]
    drone = metrics["drone"]
    coordination = metrics["coordination"]
    hybrid = run["config"]["coordination_mode"] == "hybrid"
    operational = drone["operational_drones"]
    row: dict[str, Any] = {
        "experiment_id": run["experiment_id"],
        "scenario": run["config"]["scenario_id"],
        "mode": run["config"]["coordination_mode"],
        "repetition": run["config"]["repetition"],
        "seed": run["config"]["coordination_seed"],
        "coverage_percentage": mission["coverage_percentage"],
        "completed_tasks": mission["completed_tasks"],
        "remaining_tasks": mission["pending_tasks"] + mission["active_assignments"],
        "completion_status": mission["completion_status"],
        "completion_ticks": (
            mission["elapsed_ticks"] if mission["completed"] else None
        ),
        "total_movement_steps": drone["total_movement_steps"],
        "total_distance_travelled_hex": drone["total_distance_travelled_hex"],
        "movement_steps_per_operational_drone": (
            drone["total_movement_steps"] / operational if operational else None
        ),
        "total_estimated_energy_consumed_wh": (
            drone["total_estimated_energy_consumed_wh"]
        ),
        "average_remaining_battery_percentage": (
            drone["average_remaining_battery_percentage"]
        ),
        "average_battery_at_landing_percentage": (
            metrics["landing"]["average_battery_at_landing_percentage"]
        ),
        "duplicate_active_task_ownership_count": (
            coordination["duplicate_active_task_ownership_count"]
        ),
        "task_reassignment_count": coordination["task_reassignment_count"],
        "controller_communication_failures": (
            coordination["controller_communication_failures"]
            if hybrid
            else None
        ),
        "coordination_mode_transitions": (
            coordination["coordination_mode_transitions"]
        ),
        "successful_controller_recoveries": (
            coordination["successful_controller_recoveries"] if hybrid else None
        ),
        "queen_elections": coordination["queen_elections"] if hybrid else None,
        "queen_succession_count": (
            coordination["queen_succession_count"] if hybrid else None
        ),
        "decentralized_fallback_activations": (
            coordination["decentralized_fallback_activations"] if hybrid else None
        ),
    }
    for threshold in THRESHOLDS:
        row[f"ticks_to_{threshold}_percent"] = run["threshold_ticks"].get(
            str(threshold)
        )
    return row


def aggregate_rows(rows: list[dict[str, Any]], *, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    aggregated: list[dict[str, Any]] = []
    for group_key, group_rows in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        aggregate: dict[str, Any] = dict(zip(keys, group_key))
        aggregate["runs"] = len(group_rows)
        aggregate["deterministic_repetitions"] = _metrics_identical(group_rows)
        for metric in METRIC_DIRECTIONS:
            values = [
                row[metric]
                for row in group_rows
                if isinstance(row.get(metric), (int, float))
                and not isinstance(row.get(metric), bool)
            ]
            aggregate[f"mean_{metric}"] = mean(values) if values else None
            aggregate[f"observations_{metric}"] = len(values)
        aggregate["completion_status_counts"] = {
            status: sum(row["completion_status"] == status for row in group_rows)
            for status in sorted({row["completion_status"] for row in group_rows})
        }
        aggregated.append(aggregate)
    return aggregated


def best_modes(rows: list[dict[str, Any]], *, scope: str) -> dict[str, Any]:
    selected = rows if scope == "overall" else [
        row for row in rows if row["scenario"] == scope
    ]
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_mode[row["mode"]].append(row)
    results: dict[str, Any] = {}
    for metric, direction in METRIC_DIRECTIONS.items():
        if direction == "architecture_specific":
            continue
        values = {
            mode: mean(
                float(row[metric])
                for row in mode_rows
                if isinstance(row.get(metric), (int, float))
                and not isinstance(row.get(metric), bool)
            )
            for mode, mode_rows in by_mode.items()
            if any(
                isinstance(row.get(metric), (int, float))
                and not isinstance(row.get(metric), bool)
                for row in mode_rows
            )
        }
        observation_counts = {
            mode: sum(
                isinstance(row.get(metric), (int, float))
                and not isinstance(row.get(metric), bool)
                for row in mode_rows
            )
            for mode, mode_rows in by_mode.items()
        }
        if len(set(observation_counts.values())) > 1:
            results[metric] = {
                "winner": None,
                "tied_modes": [],
                "values": values,
                "observation_counts": observation_counts,
                "status": "inconclusive_incomplete_measurements",
            }
            continue
        if not values:
            results[metric] = {"winner": None, "values": {}, "status": "unavailable"}
            continue
        best = (max if direction == "maximize" else min)(values.values())
        winners = sorted(
            mode for mode, value in values.items() if abs(value - best) <= 1e-9
        )
        results[metric] = {
            "winner": winners[0] if len(winners) == 1 else None,
            "tied_modes": winners if len(winners) > 1 else [],
            "values": values,
            "direction": direction,
            "observation_counts": observation_counts,
        }
    return results


def _metrics_identical(rows: list[dict[str, Any]]) -> bool:
    if len(rows) < 2:
        return True
    comparable = [
        {
            key: value
            for key, value in row.items()
            if key not in {"experiment_id", "repetition", "seed"}
        }
        for row in rows
    ]
    return all(item == comparable[0] for item in comparable[1:])


def aggregate_failure_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["scenario"], row["failure_type"], row["mode"])
        groups[key].append(row)
    aggregate_fields = (
        "recovery_duration_ticks",
        "coverage_before_failure_percentage",
        "coverage_after_recovery_percentage",
        "coverage_at_end_percentage",
        "completed_tasks_preserved",
        "task_reassignments_after_failure",
        "available_drones_at_end",
    )
    results = []
    for (scenario, failure_type, mode), group in sorted(groups.items()):
        summary: dict[str, Any] = {
            "scenario": scenario,
            "failure_type": failure_type,
            "mode": mode,
            "runs": len(group),
            "deterministic_repetitions": _metrics_identical(group),
        }
        for field in aggregate_fields:
            values = [
                row[field]
                for row in group
                if isinstance(row.get(field), (int, float))
                and not isinstance(row.get(field), bool)
            ]
            summary[f"mean_{field}"] = mean(values) if values else None
        summary["mission_completion_status_counts"] = {
            status: sum(
                row["mission_completion_status"] == status for row in group
            )
            for status in sorted({row["mission_completion_status"] for row in group})
        }
        summary["experiment_status_counts"] = {
            status: sum(row["experiment_status"] == status for row in group)
            for status in sorted({row["experiment_status"] for row in group})
        }
        results.append(summary)
    return results