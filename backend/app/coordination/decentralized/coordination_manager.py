from __future__ import annotations

from copy import deepcopy

from app.simulation.hex_engine import HexEngineError, HexSimulationEngine, UnreachablePath

from .config import DecentralizedConfig
from .drone_agent import DroneAgent
from .message_protocol import MessageType, PeerMessage
from .peer_network import PeerNetwork
from .peer_state import LocalPeerView, PeerRecord
from .reconciliation import ReconciliationEvent
from .task_announcement import TaskAnnouncement
from .task_negotiation import ClaimProposal, resolve_claims


class DecentralizedCoordinator:
    """Runs independent drone decisions over a deterministic in-process network."""

    def __init__(
        self,
        engine: HexSimulationEngine,
        config: DecentralizedConfig | None = None,
    ) -> None:
        self.engine = engine
        self.config = config or DecentralizedConfig()
        state = engine.get_state()
        self._agents = {
            drone_id: DroneAgent(
                drone_id,
                self.config,
                LocalPeerView(drone_id),
            )
            for drone_id in sorted(state["drones"])
        }
        self._network = PeerNetwork(
            state["mission_id"],
            {
                drone_id: tuple(drone["position"])
                for drone_id, drone in state["drones"].items()
            },
            self.config,
            self._receive,
        )
        self._claims: dict[str, list[ClaimProposal]] = {}
        self._active_claims: dict[str, str] = {}
        self._conflicts: list[dict[str, object]] = []
        self._reconciliation: list[dict[str, object]] = []
        self._message_counts: dict[str, int] = {}
        self._refresh_views(state)

    def allocate(self) -> dict[str, object]:
        assigned_before = len(self._active_claims)
        state = self.engine.get_state()
        self._refresh_views(state)
        self._announce_tasks(state)
        self._network.advance(self.engine.tick)
        proposals = [
            proposal
            for agent in self._agents.values()
            if (proposal := agent.propose_claim(self.engine.tick, state)) is not None
        ]
        self._claims = {}
        for proposal in proposals:
            self._claims.setdefault(proposal.task_id, []).append(proposal)
            self._broadcast_claim(proposal)
        self._network.advance(self.engine.tick)
        capacity = {
            task_id: 1
            for task_id, task in state["tasks"].items()
            if task["status"] in {"pending", "assigned"}
        }
        winners, losers = resolve_claims(proposals, task_capacity=capacity)
        used_drones: set[str] = set()
        for task_id in sorted(winners):
            winner = next(
                (
                    proposal
                    for proposal in winners[task_id]
                    if proposal.drone_id not in used_drones
                ),
                None,
            )
            if winner is None:
                continue
            task = state["tasks"][task_id]
            try:
                self.engine.assign_task(task_id, winner.drone_id)
                self.engine.request_move(winner.drone_id, tuple(task["target"]))
            except (HexEngineError, UnreachablePath) as exc:
                if self.engine.get_state()["tasks"][task_id]["assigned_to"] is not None:
                    self.engine.release_assignment(task_id, reason="movement_rejected")
                self._conflicts.append({
                    "task_id": task_id,
                    "winner_id": winner.drone_id,
                    "reason": str(exc),
                })
                continue
            used_drones.add(winner.drone_id)
            self._active_claims[task_id] = winner.drone_id
            self._broadcast_result(
                winner,
                MessageType.TASK_CLAIM_ACK,
                {"task_id": task_id, "drone_id": winner.drone_id},
            )
        for loser in losers:
            self._conflicts.append({
                "task_id": loser.task_id,
                "winner_id": self._active_claims.get(loser.task_id),
                "loser_id": loser.drone_id,
                "reason": "deterministic_claim_conflict",
            })
            self._broadcast_result(
                loser,
                MessageType.TASK_CLAIM_REJECT,
                {"task_id": loser.task_id, "drone_id": loser.drone_id},
            )
        self._network.advance(self.engine.tick)
        self._refresh_views(self.engine.get_state())
        if len(self._active_claims) > assigned_before:
            return self.allocate()
        return self.snapshot()

    def advance(self, ticks: int = 1) -> dict[str, object]:
        for _ in range(ticks):
            if self.engine.get_state()["status"] == "completed":
                break
            self._network.advance(self.engine.tick)
            state = self.engine.advance(1)
            self._network.advance(self.engine.tick)
            self._refresh_views(state)
            for task_id, task in state["tasks"].items():
                if task["status"] == "completed" and task_id in self._active_claims:
                    self._broadcast_completed(task_id)
                    self._active_claims.pop(task_id, None)
            self._network.advance(self.engine.tick)
            self.allocate()
        return self.snapshot()

    def recover(self, drone_ids: list[str] | None = None) -> dict[str, object]:
        state = self.engine.get_state()
        selected = sorted(drone_ids or [
            drone_id for drone_id, drone in state["drones"].items()
            if drone["status"] in {"failed", "disconnected", "returning", "parked", "stalled"}
            or not drone["operational"]
        ])
        for drone_id in selected:
            if drone_id not in state["drones"]:
                raise KeyError(f"Unknown drone: {drone_id}")
            drone = state["drones"][drone_id]
            if drone["status"] not in {"failed", "disconnected", "returning", "parked", "stalled"}:
                self.engine.mark_drone_unavailable(drone_id, reason="decentralized recovery")
            for task_id, task in state["tasks"].items():
                if task["assigned_to"] == drone_id and task["status"] != "completed":
                    self.engine.release_assignment(task_id, reason="decentralized drone failure")
                    self._active_claims.pop(task_id, None)
        return self.allocate()

    def set_partition(self, groups: list[set[str]]) -> dict[str, object]:
        self._network.set_partitions(groups)
        self._reconciliation.append({
            "tick": self.engine.tick,
            "event": "partition_updated",
            "groups": [sorted(group) for group in groups],
        })
        return self.snapshot()

    def disconnect_peer(self, drone_id: str) -> dict[str, object]:
        if drone_id not in self._agents:
            raise KeyError(f"Unknown drone: {drone_id}")
        self._network.disconnect(drone_id)
        return self.snapshot()

    def snapshot(self) -> dict[str, object]:
        state = deepcopy(self.engine.get_state())
        return {
            "mode": "decentralized",
            "engine": state,
            "peer_connectivity": {
                drone_id: [
                    peer_id
                    for peer_id in sorted(self._agents[drone_id].view.peers)
                    if self._network.is_connected(drone_id, peer_id)
                ]
                for drone_id in sorted(self._agents)
            },
            "known_peers": {
                drone_id: {
                    peer_id: {
                        "position": list(peer.position),
                        "battery_percentage": peer.battery_percentage,
                        "status": peer.status,
                        "current_task": peer.current_task,
                        "stale": peer.stale,
                        "last_sequence": peer.last_sequence,
                    }
                    for peer_id, peer in sorted(agent.view.peers.items())
                }
                for drone_id, agent in sorted(self._agents.items())
            },
            "message_counts": deepcopy(self._message_counts),
            "pending_messages": self._network.pending_count(),
            "active_claims": dict(sorted(self._active_claims.items())),
            "conflicting_claims": deepcopy(self._conflicts),
            "network_partitions": self._network_partition_snapshot(),
            "reconciliation_events": deepcopy(self._reconciliation),
            "current_drone_tasks": {
                drone_id: list(drone["assigned_work_ids"])
                for drone_id, drone in sorted(state["drones"].items())
            },
        }

    def _refresh_views(self, state: dict[str, object]) -> None:
        for agent in self._agents.values():
            agent.view.known_tasks = {
                task_id: {
                    "task_id": task_id,
                    "target": tuple(task["target"]),
                    "priority": 1,
                    "status": task["status"],
                    "owner_id": task["assigned_to"],
                }
                for task_id, task in state["tasks"].items()
            }
            agent.view.peers = {
                peer_id: PeerRecord(
                    peer_id,
                    tuple(peer["position"]),
                    float(peer["battery_percentage"]),
                    str(peer["status"]),
                    bool(peer["operational"]),
                    (peer["assigned_work_ids"] or [None])[0],
                    str(peer["communication_link"]),
                    int(peer["last_heartbeat"]),
                    self._agents[peer_id].sequence,
                )
                for peer_id, peer in state["drones"].items()
                if peer_id != agent.drone_id
            }

    def _announce_tasks(self, state: dict[str, object]) -> None:
        for agent in self._agents.values():
            for task_id, task in state["tasks"].items():
                if task["status"] == "completed":
                    continue
                message = TaskAnnouncement(
                    task_id,
                    tuple(task["target"]),
                    1,
                    str(task["status"]),
                    task["assigned_to"],
                    self.engine.tick,
                ).message(agent.drone_id, self.engine.state_manager.mission_id, agent.next_sequence())
                self._network.broadcast(message)

    def _broadcast_claim(self, proposal: ClaimProposal) -> None:
        agent = self._agents[proposal.drone_id]
        message = PeerMessage(
            MessageType.TASK_CLAIM,
            proposal.drone_id,
            None,
            self.engine.state_manager.mission_id,
            agent.next_sequence(),
            self.engine.tick,
            {
                "task_id": proposal.task_id,
                "claim_epoch": proposal.claim_epoch,
            },
        )
        self._network.broadcast(message)

    def _broadcast_result(self, proposal: ClaimProposal, kind: MessageType, payload: dict[str, object]) -> None:
        agent = self._agents[proposal.drone_id]
        self._network.send(PeerMessage(
            kind,
            proposal.drone_id,
            proposal.drone_id,
            self.engine.state_manager.mission_id,
            agent.next_sequence(),
            self.engine.tick,
            payload,
        ), proposal.drone_id)

    def _broadcast_completed(self, task_id: str) -> None:
        for agent in self._agents.values():
            self._network.broadcast(PeerMessage(
                MessageType.TASK_COMPLETED,
                agent.drone_id,
                None,
                self.engine.state_manager.mission_id,
                agent.next_sequence(),
                self.engine.tick,
                {"task_id": task_id},
            ))

    def _receive(self, recipient_id: str, message: PeerMessage) -> None:
        self._message_counts[message.message_type.value] = (
            self._message_counts.get(message.message_type.value, 0) + 1
        )
        agent = self._agents[recipient_id]
        peer = agent.view.peers.get(message.sender_id)
        if peer is not None:
            if message.sequence <= peer.last_sequence:
                peer.stale = True
                return
            peer.last_sequence = message.sequence
            peer.stale = False
        if message.message_type is MessageType.TASK_ANNOUNCEMENT:
            task_id = str(message.payload["task_id"])
            agent.view.known_tasks[task_id] = dict(message.payload)
        elif message.message_type is MessageType.TASK_COMPLETED:
            agent.completed_tasks.add(str(message.payload["task_id"]))

    def _network_partition_snapshot(self) -> list[list[str]]:
        return [sorted(group) for group in self._network._partitions]
