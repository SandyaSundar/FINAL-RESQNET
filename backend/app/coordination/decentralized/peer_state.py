from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PeerRecord:
    drone_id: str
    position: tuple[int, int]
    battery_percentage: float
    status: str
    operational: bool
    current_task: str | None
    communication_link: str
    last_heartbeat: int
    last_sequence: int = 0
    stale: bool = False


@dataclass
class LocalPeerView:
    owner_id: str
    peers: dict[str, PeerRecord] = field(default_factory=dict)
    known_tasks: dict[str, dict[str, object]] = field(default_factory=dict)
    claims: dict[str, str] = field(default_factory=dict)

    def reachable_peer_ids(self) -> list[str]:
        return [
            peer_id
            for peer_id, peer in sorted(self.peers.items())
            if not peer.stale and peer.communication_link != "none"
        ]
