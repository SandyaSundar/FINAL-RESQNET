"""Centralized task allocation over the canonical hex simulation engine."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.simulation.grid import hex_distance
from app.simulation.hex_engine import HexEngineError, HexSimulationEngine, UnreachablePath


class CentralizedCoordinationError(ValueError):
    """Raised when centralized coordination input is invalid."""


class AssignmentStatus(str, Enum):
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    UNASSIGNED = "unassigned"
    UNREACHABLE = "unreachable"
    DEFERRED = "deferred"
    ABANDONED = "abandoned"


@dataclass
class CentralAssignment:
    task_id: str
    drone_id: str | None
    target: tuple[int, int]
    status: AssignmentStatus
    reason: str | None = None


class CentralizedCoordinator:
    """Selects work and submits movement goals without moving drones itself."""

    def __init__(self, engine: HexSimulationEngine) -> None:
        if not isinstance(engine, HexSimulationEngine):
            raise TypeError("engine must be a HexSimulationEngine")
        self.engine = engine
        self._assignments: dict[str, CentralAssignment] = {}

    def allocate(self) -> dict[str, object]:
        """Allocate at most one active task per eligible drone.

        Tasks that cannot be represented by the canonical search mask remain
        deferred, and tasks with no available drone remain unassigned.
        """

        state = self.engine.get_state()
        occupied_assignments: set[str] = set()
        for task_id in sorted(state["tasks"]):
            task = state["tasks"][task_id]
            if task_id in self._assignments and self._assignments[task_id].status is AssignmentStatus.ASSIGNED:
                assignment = self._assignments[task_id]
                if assignment.drone_id is not None:
                    occupied_assignments.add(assignment.drone_id)
                continue
            if task_id in self._assignments and self._assignments[task_id].status is AssignmentStatus.COMPLETED:
                continue
            if task_id in state["deferred_task_ids"]:
                self._assignments[task_id] = CentralAssignment(
                    task_id,
                    None,
                    tuple(task["target"]),
                    AssignmentStatus.DEFERRED,
                    "outside_search_mask",
                )
                continue
            if task["status"] == "completed":
                self._assignments[task_id] = CentralAssignment(
                    task_id,
                    task["assigned_to"],
                    tuple(task["target"]),
                    AssignmentStatus.COMPLETED,
                )
                continue

        pending = [
            (task_id, task)
            for task_id, task in state["tasks"].items()
            if task["status"] != "completed"
            and task_id not in state["deferred_task_ids"]
            and not (
                task_id in self._assignments
                and self._assignments[task_id].status is AssignmentStatus.ASSIGNED
            )
        ]
        while pending:
            eligible = [
                drone
                for drone_id, drone in state["drones"].items()
                if drone_id not in occupied_assignments
                and drone["operational"]
                and drone["flight_controller_healthy"]
                and drone["communication_link"] != "none"
                and drone["status"] not in {"failed", "disconnected", "returning", "parked", "stalled"}
            ]
            if not eligible:
                for task_id, task in pending:
                    self._assignments[task_id] = CentralAssignment(
                        task_id,
                        None,
                        tuple(task["target"]),
                        AssignmentStatus.UNASSIGNED,
                        "no_eligible_drone",
                    )
                break
            task_id, task = min(
                pending,
                key=lambda item: (
                    -int(item[1].get("priority", 0)),
                    min(
                        hex_distance(tuple(drone["position"]), tuple(item[1]["target"]))
                        for drone in eligible
                    ),
                    item[0],
                ),
            )
            pending.remove((task_id, task))
            drone = min(
                eligible,
                key=lambda candidate: (
                    hex_distance(tuple(candidate["position"]), tuple(task["target"])),
                    candidate["drone_id"],
                ),
            )
            target = tuple(task["target"])
            try:
                self.engine.assign_task(task_id, drone["drone_id"])
                self.engine.request_move(drone["drone_id"], target)
            except UnreachablePath as exc:
                if self.engine.get_state()["tasks"][task_id]["assigned_to"] is not None:
                    self.engine.release_assignment(task_id, reason="unreachable_goal")
                self._assignments[task_id] = CentralAssignment(
                    task_id,
                    None,
                    target,
                    AssignmentStatus.UNREACHABLE,
                    str(exc),
                )
                continue
            except HexEngineError as exc:
                if self.engine.get_state()["tasks"][task_id]["assigned_to"] is not None:
                    self.engine.release_assignment(task_id, reason="allocation_rejected")
                self._assignments[task_id] = CentralAssignment(
                    task_id,
                    None,
                    target,
                    AssignmentStatus.UNASSIGNED,
                    str(exc),
                )
                continue
            self._assignments[task_id] = CentralAssignment(
                task_id,
                drone["drone_id"],
                target,
                AssignmentStatus.ASSIGNED,
            )
            occupied_assignments.add(drone["drone_id"])
        return self.snapshot()

    def advance(self, ticks: int = 1) -> dict[str, object]:
        self.reconcile()
        for _ in range(ticks):
            if self.engine.get_state()["status"] == "completed":
                break
            state = self.engine.advance(1)
            self.reconcile(state)
            self.allocate()
        return self.snapshot()

    def recover(self, drone_ids: list[str] | None = None) -> dict[str, object]:
        """Recover unfinished work from unavailable drones deterministically."""

        current = self.engine.get_state()
        selected_ids = set(drone_ids) if drone_ids is not None else {
            drone_id
            for drone_id, drone in current["drones"].items()
            if drone["status"] in {"failed", "disconnected", "returning", "parked", "stalled"}
            or not drone["operational"]
        }
        for drone_id in sorted(selected_ids):
            drone = current["drones"].get(drone_id)
            if drone is None:
                raise KeyError(f"Unknown drone: {drone_id}")
            if drone["status"] not in {"failed", "disconnected", "returning", "parked", "stalled"} and drone["operational"]:
                self.engine.mark_drone_unavailable(
                    drone_id,
                    reason="centralized recovery request",
                )
            for task_id, task in sorted(current["tasks"].items()):
                if task["assigned_to"] != drone_id or task["status"] == "completed":
                    continue
                target = tuple(task["target"])
                self.engine.release_assignment(task_id, reason="drone_unavailable")
                assignment = self._assignments.get(task_id)
                if assignment is None:
                    assignment = CentralAssignment(
                        task_id,
                        None,
                        target,
                        AssignmentStatus.ABANDONED,
                        "drone_unavailable",
                    )
                    self._assignments[task_id] = assignment
                else:
                    assignment.drone_id = None
                    assignment.status = AssignmentStatus.ABANDONED
                    assignment.reason = "drone_unavailable"
                replacement = self._select_drone(
                    self.engine.get_state()["drones"],
                    {
                        item.drone_id
                        for item in self._assignments.values()
                        if item.status is AssignmentStatus.ASSIGNED
                        and item.drone_id is not None
                    },
                )
                if replacement is None:
                    assignment.status = AssignmentStatus.UNASSIGNED
                    assignment.reason = "no_eligible_replacement"
                    continue
                try:
                    self.engine.assign_task(task_id, replacement["drone_id"])
                    self.engine.request_move(replacement["drone_id"], target)
                except UnreachablePath as exc:
                    assignment.status = AssignmentStatus.UNREACHABLE
                    assignment.reason = str(exc)
                    continue
                except HexEngineError as exc:
                    assignment.status = AssignmentStatus.UNASSIGNED
                    assignment.reason = str(exc)
                    continue
                assignment.drone_id = replacement["drone_id"]
                assignment.status = AssignmentStatus.ASSIGNED
                assignment.reason = "reassigned_after_failure"
        for task_id, assignment in sorted(self._assignments.items()):
            if assignment.status is AssignmentStatus.ABANDONED:
                replacement_drone = self._select_drone(
                    self.engine.get_state()["drones"],
                    {
                        item.drone_id
                        for item in self._assignments.values()
                        if item.status is AssignmentStatus.ASSIGNED
                        and item.drone_id is not None
                    },
                )
                if replacement_drone is None:
                    assignment.status = AssignmentStatus.UNASSIGNED
                    assignment.reason = "no_eligible_replacement"
                    continue
                try:
                    self.engine.assign_task(task_id, replacement_drone["drone_id"])
                    self.engine.request_move(replacement_drone["drone_id"], assignment.target)
                except UnreachablePath as exc:
                    assignment.status = AssignmentStatus.UNREACHABLE
                    assignment.reason = str(exc)
                    continue
                except HexEngineError as exc:
                    assignment.status = AssignmentStatus.UNASSIGNED
                    assignment.reason = str(exc)
                    continue
                assignment.drone_id = replacement_drone["drone_id"]
                assignment.status = AssignmentStatus.ASSIGNED
                assignment.reason = "reassigned_after_failure"
        self.reconcile(recover=False)
        return self.snapshot()

    def reconcile(
        self,
        state: dict[str, object] | None = None,
        *,
        recover: bool = True,
    ) -> None:
        """Update assignment statuses from the authoritative engine snapshot."""

        current = state or self.engine.get_state()
        drones = current["drones"]
        tasks = current["tasks"]
        for task_id, assignment in self._assignments.items():
            task = tasks.get(task_id)
            if task is None:
                continue
            if task["status"] == "completed":
                assignment.status = AssignmentStatus.COMPLETED
                continue
            if assignment.drone_id is None:
                continue
            drone = drones.get(assignment.drone_id)
            if drone is None or drone["status"] in {
                "failed",
                "disconnected",
                "returning",
                "parked",
            }:
                assignment.status = AssignmentStatus.ABANDONED
                assignment.reason = "drone_unavailable"
        if recover and any(
            assignment.status is AssignmentStatus.ABANDONED
            for assignment in self._assignments.values()
        ):
            self.recover()

    def snapshot(self) -> dict[str, object]:
        return {
            "mode": "centralized",
            "assignments": {
                task_id: {
                    "task_id": assignment.task_id,
                    "drone_id": assignment.drone_id,
                    "target": list(assignment.target),
                    "status": assignment.status.value,
                    "reason": assignment.reason,
                }
                for task_id, assignment in sorted(self._assignments.items())
            },
            "engine": deepcopy(self.engine.get_state()),
        }

    @staticmethod
    def _select_drone(
        drones: dict[str, dict[str, Any]],
        occupied_assignments: set[str],
    ) -> dict[str, Any] | None:
        eligible = [
            drone
            for drone_id, drone in drones.items()
            if drone_id not in occupied_assignments
            and drone["operational"]
            and drone["flight_controller_healthy"]
            and drone["communication_link"] != "none"
            and drone["status"] not in {"failed", "disconnected", "returning", "parked", "stalled"}
        ]
        return min(eligible, key=lambda drone: drone["drone_id"]) if eligible else None
