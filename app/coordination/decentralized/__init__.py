"""Peer-to-peer coordination over the canonical hex simulation engine."""

from .config import DecentralizedConfig
from .coordination_manager import DecentralizedCoordinator
from .message_protocol import MessageType, PeerMessage

__all__ = ["DecentralizedConfig", "DecentralizedCoordinator", "MessageType", "PeerMessage"]
