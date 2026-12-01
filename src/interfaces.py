from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import Message


@dataclass
class EnqueueResult:
    accepted: bool
    dropped_messages: List[Message] = field(default_factory=list)


@dataclass
class ServerReceiveResult:
    accepted: bool
    is_duplicate: bool
    last_seq: int
    last_sampling_time: Optional[float]


class QueuePolicy(ABC):
    """Interface for gateway queue admission and message selection strategies."""

    @abstractmethod
    def enqueue(
        self,
        msg: Message,
        queue: List[Message],
        max_queue_size: Optional[int],
        now: float,
    ) -> EnqueueResult:
        """Handle an incoming message at the gateway queue."""

    @abstractmethod
    def select_next(
        self,
        queue: List[Message],
        server_state: Dict[int, float],
        now: float,
        link_capacity: float,
    ) -> Optional[Message]:
        """Select and remove the next message to transmit from the queue."""


class ServerPolicy(ABC):
    """Interface for server-side message acceptance and freshness tracking."""

    @abstractmethod
    def on_receive(self, msg: Message, now: float) -> ServerReceiveResult:
        """Process a message arriving at the server."""

    @abstractmethod
    def latest_sampling_times(self) -> Dict[int, float]:
        """Return the latest accepted sampling_time per node_id."""
