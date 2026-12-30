from __future__ import annotations

from statistics import mean
from typing import Any


def build_performance_metrics(
    state: dict[str, Any],
    *,
    movement_steps: int,
    distance_travelled: int,
    energy_consumed_wh: float,
    event_counts: dict[str, int],
) -> dict[str, Any]:
    drones = list(state["drones"].values())
    tasks = list(state["tasks"].values())
    covered_cells = state["coverage"]["visited_cells"]
    searchable_cells = state["coverage"]["mission_cells"]
    assignments_by_task: dict[str, set[str]] = {}
    for drone in drones:
        for task_id in drone["assigned_work_ids"]:
            assignments_by_task.setdefault(task_id, set()).add(drone["drone_id"])
    for task in tasks:
        if task["status"] == "assigned" and task["assigned_to"] is not None:
            assignments_by_task.setdefault(task["task_id"], set()).add(task["assigned_to"])

    landed_batteries = [
        drone["battery_at_landing"]
        for drone in drones
        if drone["battery_at_landing"] is not None
    ]
    return {
        "mission": {
            "elapsed_ticks": state["tick"],
            "completion_status": state["status"],
            "completed": state["status"] == "completed",
            "coverage_percentage": state["coverage"]["percentage"],
            "total_searchable_cells": searchable_cells,
            "covered_cells": covered_cells,
            "remaining_uncovered_cells": searchable_cells - covered_cells,
            "completed_tasks": sum(task["status"] == "completed" for task in tasks),
            "pending_tasks": sum(task["status"] == "pending" for task in tasks),
            "active_assignments": sum(task["status"] == "assigned" for task in tasks),
        },
        "drone": {
            "total_drones": len(drones),
            "operational_drones": sum(
                drone["operational"]
                and drone["flight_controller_healthy"]
                and drone["status"] not in {"failed", "disconnected", "stalled"}
                for drone in drones
            ),
            "failed_drones": sum(
                not drone["operational"] or drone["status"] == "failed"
                for drone in drones
            ),
            "returning_drones": sum(drone["status"] == "returning" for drone in drones),
            "parked_drones": sum(drone["status"] == "parked" for drone in drones),
            "total_movement_steps": movement_steps,
            "total_distance_travelled_hex": distance_travelled,
            "average_remaining_battery_percentage": (
                mean(drone["battery_percentage"] for drone in drones)
                if drones
                else None
            ),
            "total_estimated_energy_consumed_wh": energy_consumed_wh,
        },
        "coordination": {
            "controller_communication_failures": event_counts.get(
                "controller_disconnected", 0
            ),
            "queen_elections": event_counts.get("queen_elected", 0),
            "queen_succession_count": event_counts.get("queen_succession", 0),
            "successful_controller_recoveries": event_counts.get(
                "controller_recovery_completed", 0
            ),
            "duplicate_active_task_ownership_count": sum(
                max(0, len(owners) - 1) for owners in assignments_by_task.values()
            ),
            "task_reassignment_count": event_counts.get("task_reassigned", 0),
            "coordination_mode_transitions": event_counts.get(
                "coordination_mode_changed", 0
            ),
            "decentralized_fallback_activations": event_counts.get(
                "decentralized_fallback_activated", 0
            ),
        },
        "landing": {
            "successful_landings": event_counts.get("landing_completed", 0),
            "returning_drones": sum(drone["status"] == "returning" for drone in drones),
            "occupied_landing_slots": len(state["landing"]["occupancy"]),
            "failed_landing_attempts": event_counts.get("landing_attempt_failed", 0),
            "average_battery_at_landing_percentage": (
                mean(landed_batteries) if landed_batteries else None
            ),
        },
    }
