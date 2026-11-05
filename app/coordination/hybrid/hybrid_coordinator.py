from __future__ import annotations

from copy import deepcopy

from app.coordination.centralized import CentralizedCoordinator
from app.coordination.decentralized.config import DecentralizedConfig
from app.coordination.decentralized.message_protocol import MessageType, PeerMessage
from app.coordination.decentralized.peer_network import PeerNetwork
from app.coordination.queen.candidate_scoring import score_candidate
from app.coordination.queen.config import AlgorithmConfig
from app.coordination.queen.drone import DroneState as QueenDroneState
from app.coordination.queen.queen_election import QueenElection
from app.coordination.queen.queen_state import QueenState
from app.coordination.queen.queen_succession import QueenSuccession
from app.mission.state_manager import CoordinationMode
from app.simulation.dataset_mapping import mapping_config, mapped_base_position
from app.simulation.drone_state import DroneRole, DroneStatus
from app.simulation.hex_engine import HexEngineError, HexSimulationEngine, UnreachablePath
from app.simulation.grid import SEARCHABLE_CELLS, cell_id, hex_distance

from .config import HybridConfig
from .sector_sweep import SectorSweep


class HybridCoordinator:
    """Coordinates controller fallback, Queen leadership, and worker execution."""

    def __init__(
        self,
        engine: HexSimulationEngine,
        config: HybridConfig | None = None,
    ) -> None:
        self.engine = engine
        self.config = config or HybridConfig()
        self.operating_state = "CENTRALIZED"
        self.controller_loss_epoch = 0
        self.election_result: dict[str, object] | None = None
        self.quorum_status = {"required": 0, "received": 0, "established": False}
        self.succession_events: list[dict[str, object]] = []
        self.reconciliation_status = "not_required"
        self._active_claims: dict[str, str] = {}
        self._queen_task: str | None = None
        self._worker_assignments: dict[str, list[str]] = {}
        self._sector_allocation: dict[str, object] = {}
        self._message_counts: dict[str, int] = {}
        self._election_ids: set[str] = set()
        self._failed_queens: set[str] = set()
        self._queen_state = QueenState()
        state = engine.get_state()
        self._network = PeerNetwork(
            state["mission_id"],
            {
                drone_id: tuple(drone["position"])
                for drone_id, drone in state["drones"].items()
            },
            DecentralizedConfig(
                peer_range=self.config.peer_range,
                packet_loss_rate=self.config.packet_loss_rate,
                message_delay=self.config.message_delay,
                random_seed=self.config.random_seed,
            ),
            self._receive,
        )
        mapping = mapping_config(engine.scenario.scenario_id)
        self._operational_base = mapped_base_position(
            engine.scenario.scenario_id,
            mapping.source_base_position,
        )
        self._sweep = SectorSweep(self._operational_base, self.config.sector_count)
        self._reference_distance = max(
            hex_distance(self._operational_base, cell_coordinate)
            for cell_id_value in SEARCHABLE_CELLS
            if (
                cell_coordinate := self._cell_coordinate(cell_id_value)
            ) is not None
        )
        self._queen_election = QueenElection(self._queen_config(), self._queen_state)
        self._succession = QueenSuccession(self._queen_election)
        self._centralized = CentralizedCoordinator(engine)

    def allocate(self) -> dict[str, object]:
        if self.operating_state == "CENTRALIZED":
            self._centralized.allocate()
        elif self.operating_state == "HYBRID_QUEEN_ACTIVE":
            self._monitor_queen(self.engine.get_state())
            if self.operating_state == "HYBRID_QUEEN_ACTIVE":
                self._allocate_queen_and_workers()
                self._sync_committed_roles()
        return self.snapshot()

    def advance(self, ticks: int = 1) -> dict[str, object]:
        for _ in range(ticks):
            if self.engine.get_state()["status"] == "completed":
                break
            self.engine.advance(1)
            if self.operating_state == "HYBRID_QUEEN_ACTIVE":
                self._network.advance(self.engine.tick)
                self._broadcast_queen_heartbeat()
                self._monitor_queen(self.engine.get_state())
                self._allocate_queen_and_workers()
                self._sync_committed_roles()
            elif self.operating_state == "CENTRALIZED":
                self._centralized.reconcile()
                self._centralized.allocate()
        return self.snapshot()

    def recover(self, drone_ids: list[str] | None = None) -> dict[str, object]:
        selected = set(drone_ids or [])
        state = self.engine.get_state()
        if not selected:
            selected = {
                drone_id
                for drone_id, drone in state["drones"].items()
                if drone["status"] in {"failed", "disconnected", "returning", "parked", "stalled"}
                or not drone["operational"]
            }
        queen_id = self.engine.state_manager.snapshot()["queen"]["drone_id"]
        if queen_id in selected:
            self._fail_queen(queen_id)
        else:
            for drone_id in sorted(selected):
                self.engine.mark_drone_unavailable(
                    drone_id,
                    reason="hybrid recovery request",
                )
                self._release_drone_tasks(drone_id)
            if self.operating_state == "CENTRALIZED":
                self._centralized.recover(list(selected))
            else:
                self._allocate_queen_and_workers()
        return self.snapshot()

    def controller_disconnected(self) -> dict[str, object]:
        if self.operating_state != "CENTRALIZED":
            return self.snapshot()
        self.controller_loss_epoch += 1
        self.operating_state = "DECENTRALIZED_FALLBACK"
        partition_groups = self.engine.get_state()["network"]["partition_groups"]
        self.engine.update_controller_state(False, partition_groups)
        self._queen_election.controller_disconnected()
        self._elect()
        if self.quorum_status["established"]:
            self.operating_state = "HYBRID_QUEEN_ACTIVE"
            self._allocate_queen_and_workers()
            self._sync_committed_roles()
        else:
            self.engine.state_manager.record_event("decentralized_fallback_activated")
        return self.snapshot()

    def controller_reconnected(self) -> dict[str, object]:
        if self.operating_state == "CENTRALIZED":
            return self.snapshot()
        self.operating_state = "CENTRALIZED_RECOVERY"
        self.reconciliation_status = "in_progress"
        self.engine.state_manager.set_coordination_mode(
            CoordinationMode.CENTRALIZED_RECOVERY
        )
        self._reconcile_before_controller_return()
        self.engine.update_controller_state(True)
        self.engine.state_manager.set_coordination_mode(CoordinationMode.CENTRALIZED)
        self.operating_state = "CENTRALIZED"
        self.reconciliation_status = "completed"
        self.engine.state_manager.record_event("controller_recovery_completed")
        self._centralized.allocate()
        return self.snapshot()

    def set_partition(self, groups: list[set[str]]) -> dict[str, object]:
        self._network.set_partitions(groups)
        self.engine.update_controller_state(
            self.operating_state == "CENTRALIZED",
            {str(index): group for index, group in enumerate(groups)},
        )
        return self.snapshot()

    def snapshot(self) -> dict[str, object]:
        state = deepcopy(self.engine.get_state())
        mission = state["queen"]
        return {
            "mode": "hybrid",
            "operating_state": self.operating_state,
            "controller_connected": state["network"]["controller_available"],
            "queen": mission,
            "leadership_epoch": mission["leadership_epoch"],
            "election_result": deepcopy(self.election_result),
            "quorum": deepcopy(self.quorum_status),
            "peer_connectivity": {
                drone_id: [
                    peer_id
                    for peer_id in sorted(state["drones"])
                    if peer_id != drone_id
                    and self._network.is_connected(drone_id, peer_id)
                ]
                for drone_id in sorted(state["drones"])
            },
            "queen_task": self._queen_task,
            "worker_assignments": deepcopy(self._worker_assignments),
            "sector_allocation": deepcopy(self._sector_allocation),
            "succession_events": deepcopy(self.succession_events),
            "reconciliation_status": self.reconciliation_status,
            "message_counts": deepcopy(self._message_counts),
            "active_claims": dict(sorted(self._active_claims.items())),
            "engine": state,
        }

    def _queen_config(self) -> AlgorithmConfig:
        return AlgorithmConfig(
            battery_weight=self.config.battery_weight,
            distance_weight=self.config.distance_weight,
            workload_weight=self.config.workload_weight,
            minimum_queen_battery=self.config.minimum_queen_battery,
            maximum_reference_distance=float(self._reference_distance)
            if hasattr(self, "_reference_distance")
            else 1.0,
            heartbeat_timeout=self.config.heartbeat_timeout,
        )

    def _elect(self) -> None:
        state = self.engine.get_state()
        candidates = self._queen_drones(state)
        election_id = f"{state['mission_id']}:{self.controller_loss_epoch}"
        if election_id in self._election_ids:
            return
        self._election_ids.add(election_id)
        ranked = sorted(
            (
                (drone, score_candidate(drone, self._queen_election.config))
                for drone in candidates
            ),
            key=lambda item: (-item[1].total_score, item[0].drone_id),
        )
        required = len(candidates) // 2 + 1
        initiator = ranked[0][0].drone_id if ranked else None
        voter_ids = {
            drone.drone_id
            for drone in candidates
            if initiator is not None
            and self._network.is_connected(initiator, drone.drone_id)
        }
        self.quorum_status = {
            "required": required,
            "received": len(voter_ids),
            "established": len(voter_ids) >= required,
        }
        for drone, score in ranked:
            self._broadcast_election(
                election_id,
                drone.drone_id,
                score.total_score,
                self.engine.tick,
            )
        self._network.advance(self.engine.tick)
        if not self.quorum_status["established"]:
            self.election_result = {
                "status": "no-quorum",
                "election_id": election_id,
                "epoch": self._next_epoch(),
            }
            return
        result = self._queen_election.elect(
            candidates,
            voters=voter_ids,
            election_id=election_id,
            current_step=self.engine.tick,
        )
        self.election_result = {
            "status": result.status,
            "election_id": result.election_id,
            "queen_id": result.queen_id,
            "epoch": result.epoch,
            "candidate_scores": [
                {
                    "drone_id": item.drone_id,
                    "battery_score": item.battery_score,
                    "distance_score": item.distance_score,
                    "workload_score": item.workload_score,
                    "total_score": item.total_score,
                }
                for item in result.candidate_scores
            ],
        }
        if result.queen_id is not None:
            self._commit_queen(result.queen_id, result.epoch)

    def _commit_queen(self, queen_id: str, epoch: int) -> None:
        state = self.engine.get_state()
        candidate = state["drones"].get(queen_id)
        if (
            candidate is None
            or not candidate["operational"]
            or not candidate["flight_controller_healthy"]
            or candidate["communication_link"] == "none"
            or candidate["status"]
            in {"failed", "disconnected", "returning", "parked", "stalled"}
            or candidate["battery_percentage"] < self.config.minimum_queen_battery
        ):
            raise ValueError(f"Queen candidate is no longer eligible: {queen_id}")
        old_queen = state["queen"]["drone_id"]
        self.engine.state_manager.update_queen(queen_id, epoch)
        if old_queen and old_queen != queen_id:
            self.engine.state_manager.update_drone_role(
                old_queen,
                DroneRole.WORKER,
                epoch,
            )
        self.engine.state_manager.update_drone_role(
            queen_id,
            DroneRole.QUEEN,
            epoch,
        )
        self.engine.record_heartbeat(queen_id)

    def _allocate_queen_and_workers(self) -> None:
        state = self.engine.get_state()
        queen_id = state["queen"]["drone_id"]
        if queen_id is None:
            return
        active = {
            task_id: task["assigned_to"]
            for task_id, task in state["tasks"].items()
            if task["status"] == "assigned" and task["assigned_to"] is not None
        }
        self._queen_task = next(
            (
                task_id
                for task_id, assigned_drone in active.items()
                if assigned_drone == queen_id
            ),
            None,
        )
        self._active_claims = dict(active)
        occupied = set(active.values())
        available = [
            drone_id
            for drone_id, drone in sorted(state["drones"].items())
            if drone_id not in occupied
            and drone["operational"]
            and drone["flight_controller_healthy"]
            and drone["status"] not in {"failed", "disconnected", "returning", "parked", "stalled"}
        ]
        tasks = [
            (task_id, task)
            for task_id, task in state["tasks"].items()
            if task["status"] == "pending"
        ]
        tasks.sort(key=lambda item: self._task_sort_key(item, state["drones"]))
        assignments: dict[str, list[str]] = {}
        for task_id, task in tasks:
            candidate_ids = [drone_id for drone_id in available if drone_id not in occupied]
            if not candidate_ids:
                break
            winner = min(
                candidate_ids,
                key=lambda drone_id: (
                    hex_distance(tuple(state["drones"][drone_id]["position"]), tuple(task["target"])),
                    drone_id,
                ),
            )
            try:
                self.engine.assign_task(task_id, winner)
                self.engine.request_move(winner, tuple(task["target"]))
            except (HexEngineError, UnreachablePath):
                if self.engine.get_state()["tasks"][task_id]["assigned_to"] is not None:
                    self.engine.release_assignment(task_id, reason="movement_rejected")
                continue
            occupied.add(winner)
            active[task_id] = winner
            assignments.setdefault(winner, []).append(task_id)
            if winner == queen_id:
                self._queen_task = task_id
        self._worker_assignments = {
            drone_id: task_ids
            for drone_id, task_ids in assignments.items()
            if drone_id != queen_id
        }
        self._active_claims = dict(active)
        worker_targets = {
            tuple(task["target"])
            for task_id, task in state["tasks"].items()
            if task["assigned_to"] not in {None, queen_id}
        }
        covered = set(state["coverage"]["visited_cell_ids"])
        sector = self._sweep.sector_for(self._operational_base)
        sweep_target = self._sweep.next_target(
            queen_position=tuple(state["drones"][queen_id]["position"]),
            covered_cells=covered,
            worker_targets=worker_targets,
            queen_sector=sector,
        )
        if self._queen_task is None and sweep_target is not None:
            try:
                self.engine.request_move(queen_id, sweep_target)
            except (HexEngineError, UnreachablePath):
                sweep_target = None
        self._sector_allocation = {
            "queen_sector": sector,
            "target": list(sweep_target) if sweep_target else None,
            "operational_base": list(self._operational_base),
        }

    def _sync_committed_roles(self) -> None:
        state = self.engine.get_state()
        queen_id = state["queen"]["drone_id"]
        epoch = state["queen"]["leadership_epoch"]
        if queen_id is None:
            return
        for drone_id, drone in state["drones"].items():
            target = DroneRole.QUEEN if drone_id == queen_id else DroneRole.WORKER
            if drone["role"] != target.value:
                self.engine.state_manager.update_drone_role(
                    drone_id,
                    target,
                    epoch,
                )

    def _monitor_queen(self, state: dict[str, object]) -> None:
        queen_id = state["queen"]["drone_id"]
        if queen_id is None:
            return
        drone = state["drones"].get(queen_id)
        if drone is None:
            self._fail_queen(queen_id)
            return
        if drone["status"] in {"returning", "parked", "stalled"}:
            self._fail_queen(queen_id, preserve_status=True)
            return
        if (
            drone["operational"]
            and drone["flight_controller_healthy"]
            and drone["communication_link"] != "none"
            and drone["battery_percentage"] < self.config.minimum_queen_battery
        ):
            self.engine._prepare_low_battery_return(queen_id)
            updated = self.engine.get_state()["drones"][queen_id]
            if updated["status"] in {"returning", "parked", "stalled"}:
                self._fail_queen(queen_id, preserve_status=True)
                return
        queen = self._queen_drones(state, ids={queen_id})
        if not queen or self._succession.detect_failure(queen[0], self.engine.tick):
            self._fail_queen(queen_id)

    def _fail_queen(self, queen_id: str, *, preserve_status: bool = False) -> None:
        if not preserve_status:
            self.engine.mark_drone_unavailable(
                queen_id,
                reason="hybrid Queen failure",
            )
        self._release_drone_tasks(queen_id)
        self._failed_queens.add(queen_id)
        self.controller_loss_epoch += 1
        epoch = self._next_epoch()
        self.engine.state_manager.update_drone_role(queen_id, DroneRole.WORKER, epoch)
        self._queen_election.state.failed_queens.add(queen_id)
        self._queen_election.state.clear_queen()
        self.election_result = None
        self._elect()
        if (
            self.quorum_status["established"]
            and self.election_result
            and self.election_result.get("status") == "elected"
            and self.election_result.get("queen_id") is not None
        ):
            self.operating_state = "HYBRID_QUEEN_ACTIVE"
            self.succession_events.append({
                "tick": self.engine.tick,
                "failed_queen": queen_id,
                "replacement": self.election_result.get("queen_id"),
                "epoch": self.election_result.get("epoch"),
            })
            self.engine.state_manager.record_event(
                "queen_succession",
                drone_id=self.election_result.get("queen_id"),
                details={
                    "failed_queen": queen_id,
                    "epoch": self.election_result.get("epoch"),
                },
            )
            self._allocate_queen_and_workers()
            self._sync_committed_roles()
        else:
            self.engine.state_manager.update_queen(None, epoch)
            self.operating_state = "DECENTRALIZED_FALLBACK"
            self.engine.state_manager.record_event("decentralized_fallback_activated")

    def _release_drone_tasks(self, drone_id: str) -> None:
        state = self.engine.get_state()
        for task_id, task in state["tasks"].items():
            if task["assigned_to"] == drone_id and task["status"] != "completed":
                self.engine.release_assignment(task_id, reason="hybrid drone failure")
                self._active_claims.pop(task_id, None)

    def _reconcile_before_controller_return(self) -> None:
        state = self.engine.get_state()
        queen_id = state["queen"]["drone_id"]
        epoch = state["queen"]["leadership_epoch"]
        if queen_id is not None:
            self.engine.state_manager.update_queen(None, epoch)
            self.engine.state_manager.update_drone_role(
                queen_id,
                DroneRole.WORKER,
                epoch,
            )
        self._queen_state.clear_queen()
        for task_id, task in sorted(state["tasks"].items()):
            if task["status"] == "assigned" and task["assigned_to"] is not None:
                self.engine.release_assignment(
                    task_id,
                    reason="controller_recovery_reconciliation",
                )
        self._centralized = CentralizedCoordinator(self.engine)
        self._active_claims.clear()
        self._queen_task = None
        self._worker_assignments.clear()
        self._sector_allocation.clear()

    def _queen_drones(
        self,
        state: dict[str, object],
        ids: set[str] | None = None,
    ) -> list[QueenDroneState]:
        result = []
        for drone_id, drone in state["drones"].items():
            if ids is not None and drone_id not in ids:
                continue
            if ids is None and drone["status"] in {
                "failed",
                "disconnected",
                "returning",
                "parked",
                "stalled",
            }:
                continue
            result.append(
                QueenDroneState(
                    drone_id=drone_id,
                    battery_percentage=float(drone["battery_percentage"]),
                    position=tuple(drone["position"]),
                    distance_to_coordination_point=float(
                        hex_distance(tuple(drone["position"]), self._operational_base)
                    ),
                    pending_workload=len(drone["pending_work_queue"]),
                    operational=bool(drone["operational"]),
                    flight_controller_healthy=bool(drone["flight_controller_healthy"]),
                    can_communicate=drone["communication_link"] != "none",
                    is_queen=drone["role"] == DroneRole.QUEEN.value,
                    assigned_task_ids=list(drone["assigned_work_ids"]),
                    completed_task_ids=list(drone["completed_work_ids"]),
                    last_heartbeat=int(drone["last_heartbeat"]),
                )
            )
        return result

    def _task_sort_key(self, item: tuple[str, dict[str, object]], drones: dict[str, dict[str, object]]) -> tuple[float, str]:
        task_id, task = item
        definition = next(
            (definition for definition in self.engine.scenario.tasks if definition.task_id == task_id),
            None,
        )
        return (-float(definition.priority if definition is not None else 0), task_id)

    def _broadcast_election(
        self,
        election_id: str,
        candidate_id: str,
        candidate_score: float,
        tick: int,
    ) -> None:
        state = self.engine.get_state()
        for sender_id in sorted(state["drones"]):
            message = PeerMessage(
                MessageType.STATE_RECONCILIATION,
                sender_id,
                None,
                state["mission_id"],
                tick + 1,
                tick,
                {
                    "kind": "election_proposal",
                    "election_id": election_id,
                    "leadership_epoch": self._next_epoch(),
                    "candidate_id": candidate_id,
                    "candidate_score": candidate_score,
                    "sender_id": sender_id,
                },
            )
            self._network.broadcast(message)

    def _receive(self, recipient_id: str, message: PeerMessage) -> None:
        self._message_counts[message.message_type.value] = (
            self._message_counts.get(message.message_type.value, 0) + 1
        )
        if message.mission_id != self.engine.state_manager.mission_id:
            return
        state = self.engine.get_state()
        sender = state["drones"].get(message.sender_id)
        if sender is None or message.sender_id in self._failed_queens:
            return
        if message.message_type is MessageType.HEARTBEAT:
            if (
                message.sender_id != state["queen"]["drone_id"]
                or message.payload.get("leadership_epoch")
                != state["queen"]["leadership_epoch"]
                or not sender["operational"]
                or not sender["flight_controller_healthy"]
                or sender["communication_link"] == "none"
                or sender["status"]
                in {"failed", "disconnected", "returning", "parked", "stalled"}
            ):
                return
            self.engine.record_heartbeat(message.sender_id)
            return
        if message.payload.get("kind") == "election_proposal":
            expected = f"{message.mission_id}:{self.controller_loss_epoch}"
            if message.payload.get("election_id") != expected:
                return
            if int(message.payload.get("leadership_epoch", -1)) < self._next_epoch():
                return

    def _broadcast_queen_heartbeat(self) -> None:
        state = self.engine.get_state()
        queen_id = state["queen"]["drone_id"]
        if queen_id is None:
            return
        queen = state["drones"][queen_id]
        if (
            not queen["operational"]
            or not queen["flight_controller_healthy"]
            or queen["communication_link"] == "none"
            or queen["status"]
            in {"failed", "disconnected", "returning", "parked", "stalled"}
        ):
            return
        self._network.broadcast(
            PeerMessage(
                MessageType.HEARTBEAT,
                queen_id,
                None,
                state["mission_id"],
                self.engine.tick + 1,
                self.engine.tick,
                {"leadership_epoch": state["queen"]["leadership_epoch"]},
            )
        )
        self._network.advance(self.engine.tick)

    def _next_epoch(self) -> int:
        return self.engine.state_manager.snapshot()["queen"]["leadership_epoch"] + 1

    @staticmethod
    def _cell_coordinate(identifier: int) -> tuple[int, int] | None:
        return (identifier % 25, identifier // 25)
