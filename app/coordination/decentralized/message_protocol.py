from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any
from uuid import uuid4


class MessageType(str, Enum):
    HEARTBEAT = "heartbeat"
    PEER_DISCOVERY = "peer_discovery"
    TASK_ANNOUNCEMENT = "task_announcement"
    TASK_CLAIM = "task_claim"
    TASK_CLAIM_ACK = "task_claim_ack"
    TASK_CLAIM_REJECT = "task_claim_reject"
    TASK_RELEASE = "task_release"
    TASK_COMPLETED = "task_completed"
    STATUS_UPDATE = "status_update"
    NETWORK_RECONNECT = "network_reconnect"
    STATE_RECONCILIATION = "state_reconciliation"


@dataclass(frozen=True)
class PeerMessage:
    message_type: MessageType | str
    sender_id: str
    recipient_id: str | None
    mission_id: str
    sequence: int
    tick: int
    payload: dict[str, Any]
    message_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.message_type, MessageType):
            object.__setattr__(self, "message_type", MessageType(self.message_type))
        if not self.sender_id or (
            self.recipient_id is not None and not self.recipient_id
        ):
            raise ValueError("message sender and recipient are invalid")
        if not self.mission_id or self.sequence < 1 or self.tick < 0:
            raise ValueError("message identity and ordering fields are invalid")
        if not isinstance(self.payload, dict):
            raise TypeError("message payload must be a dictionary")
        if not self.message_id:
            object.__setattr__(self, "message_id", str(uuid4()))
