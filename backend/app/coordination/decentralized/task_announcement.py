from __future__ import annotations

from dataclasses import dataclass

from .message_protocol import MessageType, PeerMessage


@dataclass(frozen=True)
class TaskAnnouncement:
    task_id: str
    target: tuple[int, int]
    priority: int
    status: str
    owner_id: str | None
    tick: int

    def message(self, sender_id: str, mission_id: str, sequence: int) -> PeerMessage:
        return PeerMessage(
            MessageType.TASK_ANNOUNCEMENT,
            sender_id,
            None,
            mission_id,
            sequence,
            self.tick,
            {
                "task_id": self.task_id,
                "target": list(self.target),
                "priority": self.priority,
                "status": self.status,
                "owner_id": self.owner_id,
            },
        )
