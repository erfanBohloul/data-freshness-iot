from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional


class EventType(Enum):
    SAMPLE = auto()
    QUEUE_ARRIVAL = auto()
    TX_START = auto()
    TX_END = auto()
    ACK_RECEIVED = auto()
    RETX_TIMEOUT = auto()
    LINK_DOWN = auto()
    LINK_UP = auto()


@dataclass(order=True)
class Event:
    time: float
    order: int
    event_type: EventType = field(compare=False)
    payload: Dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass
class Message:
    node_id: int
    seq_num: int
    sampling_time: float
    size: float = 1.0
    arrival_time: Optional[float] = None
    tx_attempts: int = 0

    @property
    def key(self) -> str:
        return f"n{self.node_id}-s{self.seq_num}"


@dataclass
class NodeConfig:
    node_id: int
    period: float
    start_time: float = 0.0
    message_size: float = 1.0


@dataclass
class SimConfig:
    duration: float
    nodes: List[NodeConfig]
    local_delay: float = 0.0
    link_capacity: float = 1.0
    queue_size: Optional[int] = None
    error_rate: float = 0.0
    ack_error_rate: float = 0.0
    ack_delay: float = 0.0
    retx_timeout: float = 2.0
    max_retransmissions: int = 3
    energy_per_tx: float = 1.0
    seed: int = 42
    link_outages: List[Dict[str, float]] = field(default_factory=list)
