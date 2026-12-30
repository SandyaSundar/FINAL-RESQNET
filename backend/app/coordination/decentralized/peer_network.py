from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable

from app.simulation.grid import hex_distance

from .config import DecentralizedConfig
from .message_protocol import PeerMessage


@dataclass(frozen=True)
class _QueuedMessage:
    deliver_tick: int
    recipient_id: str
    message: PeerMessage


class PeerNetwork:
    """Deterministic in-process transport; it is not a physical network."""

    def __init__(
        self,
        mission_id: str,
        peers: dict[str, tuple[int, int]],
        config: DecentralizedConfig,
        handler: Callable[[str, PeerMessage], None],
    ) -> None:
        self.mission_id = mission_id
        self.positions = dict(peers)
        self.config = config
        self.handler = handler
        self.current_tick = 0
        self._queue: list[_QueuedMessage] = []
        self._seen: set[tuple[str, str]] = set()
        self._disabled: set[str] = set()
        self._partitions: list[set[str]] = []
        self._random = random.Random(config.random_seed)
        self.sent = 0
        self.delivered = 0
        self.dropped = 0
        self.duplicates = 0

    def set_partitions(self, groups: list[set[str]]) -> None:
        self._partitions = [set(group) for group in groups if group]

    def disconnect(self, drone_id: str) -> None:
        self._disabled.add(drone_id)

    def reconnect(self, drone_id: str) -> None:
        self._disabled.discard(drone_id)

    def is_connected(self, sender_id: str, recipient_id: str) -> bool:
        return self._connected(sender_id, recipient_id)

    def pending_count(self) -> int:
        return len(self._queue)

    def broadcast(self, message: PeerMessage) -> None:
        for recipient_id in sorted(self.positions):
            if recipient_id != message.sender_id:
                self.send(message, recipient_id)

    def send(self, message: PeerMessage, recipient_id: str) -> None:
        if message.mission_id != self.mission_id or recipient_id not in self.positions:
            raise ValueError("message mission or recipient is invalid")
        self.sent += 1
        if not self._connected(message.sender_id, recipient_id):
            self.dropped += 1
            return
        if self._random.random() < self.config.packet_loss_rate:
            self.dropped += 1
            return
        self._queue.append(_QueuedMessage(
            self.current_tick + self.config.message_delay,
            recipient_id,
            message,
        ))

    def advance(self, tick: int) -> None:
        if tick < self.current_tick:
            raise ValueError("network tick must be monotonic")
        self.current_tick = tick
        ready = [item for item in self._queue if item.deliver_tick <= tick]
        self._queue = [item for item in self._queue if item.deliver_tick > tick]
        for item in sorted(ready, key=lambda queued: (
            queued.deliver_tick,
            queued.message.sequence,
            queued.message.sender_id,
            queued.recipient_id,
        )):
            key = (item.recipient_id, item.message.message_id)
            if key in self._seen:
                self.duplicates += 1
                continue
            if not self._connected(item.message.sender_id, item.recipient_id):
                self.dropped += 1
                continue
            self._seen.add(key)
            self.delivered += 1
            self.handler(item.recipient_id, item.message)

    def _connected(self, sender_id: str, recipient_id: str) -> bool:
        if sender_id in self._disabled or recipient_id in self._disabled:
            return False
        if hex_distance(self.positions[sender_id], self.positions[recipient_id]) > self.config.peer_range:
            return False
        if not self._partitions:
            return True
        sender_group = next((group for group in self._partitions if sender_id in group), None)
        recipient_group = next((group for group in self._partitions if recipient_id in group), None)
        return sender_group is not None and sender_group is recipient_group
