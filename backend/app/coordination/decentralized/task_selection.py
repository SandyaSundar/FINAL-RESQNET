from __future__ import annotations

from dataclasses import dataclass

from app.simulation.grid import hex_distance

from .config import DecentralizedConfig


@dataclass(frozen=True)
class TaskUtility:
    task_id: str
    score: float
    distance: int


def score_task(
    position: tuple[int, int],
    battery_percentage: float,
    task: dict[str, object],
    config: DecentralizedConfig,
) -> TaskUtility:
    target = tuple(task["target"])
    distance = hex_distance(position, target)
    priority = float(task["priority"]) / 5.0
    distance_score = 1.0 / (1.0 + distance)
    battery_score = max(0.0, min(1.0, battery_percentage / 100.0))
    return TaskUtility(
        str(task["task_id"]),
        config.priority_weight * priority
        + config.distance_weight * distance_score
        + config.battery_weight * battery_score,
        distance,
    )


def select_task(
    position: tuple[int, int],
    battery_percentage: float,
    tasks: dict[str, dict[str, object]],
    config: DecentralizedConfig,
) -> TaskUtility | None:
    candidates = [
        score_task(position, battery_percentage, task, config)
        for task in tasks.values()
        if task["status"] in {"pending", "assigned"}
        and task["owner_id"] is None
    ]
    return max(candidates, key=lambda item: (item.score, -item.distance, item.task_id), default=None)
