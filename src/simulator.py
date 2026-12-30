import heapq
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Generic, List, Optional, TypeVar

from .interfaces import QueuePolicy, ServerPolicy
from .models import Event, EventType, Message, NodeConfig, SimConfig

Q = TypeVar("Q", bound=QueuePolicy)
S = TypeVar("S", bound=ServerPolicy)


@dataclass
class SimStats:
    total_generated: int = 0
    total_transmissions: int = 0
    total_retransmissions: int = 0
    total_acks: int = 0
    total_duplicates_at_server: int = 0
    total_dropped_queue: int = 0
    total_expired_retx: int = 0
    total_traffic_sent: float = 0.0
    total_energy: float = 0.0
    trace: List[Dict[str, Any]] = field(default_factory=list)
    aoi_updates: List[Dict[str, Any]] = field(default_factory=list)


class Simulator(Generic[Q, S]):
    """Discrete-event simulator for multi-node IoT data freshness."""

    def __init__(
        self,
        config: SimConfig,
        queue_policy: Q,
        server_policy: S,
    ) -> None:
        self.config = config
        self.queue_policy = queue_policy
        self.server_policy = server_policy

        self.rng = random.Random(config.seed)
        self.now: float = 0.0
        self._event_heap: List[Event] = []
        self._event_order: int = 0

        self.queue: List[Message] = []
        self.link_up: bool = True
        self.in_flight: Optional[Message] = None
        self._active_token: Optional[int] = None
        self._token_counter: int = 0
        self._waiting_for_link_retx: bool = False

        self._node_map: Dict[int, NodeConfig] = {n.node_id: n for n in config.nodes}
        self._initialized: bool = False
        self.stats = SimStats()

    def _schedule(
        self,
        time: float,
        event_type: EventType,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        if time > self.config.duration:
            return
        self._event_order += 1
        heapq.heappush(
            self._event_heap,
            Event(
                time=time,
                order=self._event_order,
                event_type=event_type,
                payload=payload or {},
            ),
        )

    def _log(self, event_type: str, **details: Any) -> None:
        entry = {"time": round(self.now, 6), "event": event_type}
        entry.update(details)
        self.stats.trace.append(entry)

    def _setup(self) -> None:
        for node in self.config.nodes:
            self._schedule(
                node.start_time,
                EventType.SAMPLE,
                {"node_id": node.node_id, "seq_num": 1},
            )
        for outage in self.config.link_outages:
            self._schedule(outage["start"], EventType.LINK_DOWN)
            self._schedule(outage["end"], EventType.LINK_UP)

    def initialize(self) -> None:
        if not self._initialized:
            self._setup()
            self._initialized = True

    def step(self) -> Optional[Event]:
        self.initialize()
        if not self._event_heap:
            return None
        event = heapq.heappop(self._event_heap)
        self.now = event.time
        self._dispatch(event)
        return event

    def run_until(self, target_time: float) -> None:
        self.initialize()
        limit = min(target_time, self.config.duration)
        while self._event_heap and self._event_heap[0].time <= limit:
            self.step()
        if self.now < limit:
            self.now = limit

    def set_link_up(self, up: bool) -> None:
        if up == self.link_up:
            return
        if up:
            self._on_link_up({})
        else:
            self._on_link_down({})

    def run(self) -> SimStats:
        self.initialize()
        while self._event_heap:
            self.step()
        return self.stats

    def _dispatch(self, event: Event) -> None:
        handlers = {
            EventType.SAMPLE: self._on_sample,
            EventType.QUEUE_ARRIVAL: self._on_queue_arrival,
            EventType.TX_START: self._on_tx_start,
            EventType.TX_END: self._on_tx_end,
            EventType.ACK_RECEIVED: self._on_ack_received,
            EventType.RETX_TIMEOUT: self._on_retx_timeout,
            EventType.LINK_DOWN: self._on_link_down,
            EventType.LINK_UP: self._on_link_up,
        }
        handlers[event.event_type](event.payload)

    def _on_sample(self, payload: Dict[str, Any]) -> None:
        node = self._node_map[payload["node_id"]]
        seq_num = payload["seq_num"]
        msg = Message(
            node_id=node.node_id,
            seq_num=seq_num,
            sampling_time=self.now,
            size=node.message_size,
        )
        self.stats.total_generated += 1
        self._log("SAMPLE", node_id=node.node_id, seq_num=seq_num)

        self._schedule(
            self.now + self.config.local_delay,
            EventType.QUEUE_ARRIVAL,
            {"msg": msg},
        )
        self._schedule(
            self.now + node.period,
            EventType.SAMPLE,
            {"node_id": node.node_id, "seq_num": seq_num + 1},
        )

    def _on_queue_arrival(self, payload: Dict[str, Any]) -> None:
        msg: Message = payload["msg"]
        msg.arrival_time = self.now
        result = self.queue_policy.enqueue(
            msg, self.queue, self.config.queue_size, self.now
        )
        for dropped in result.dropped_messages:
            self.stats.total_dropped_queue += 1
            self._log("QUEUE_DROP", node_id=dropped.node_id, seq_num=dropped.seq_num)

        if result.accepted:
            self._log(
                "QUEUE_ARRIVAL",
                node_id=msg.node_id,
                seq_num=msg.seq_num,
                queue_len=len(self.queue),
            )
            self._try_start_tx()

    def _try_start_tx(self) -> None:
        if self.in_flight is not None or not self.link_up or not self.queue:
            return
        next_msg = self.queue_policy.select_next(
            self.queue,
            self.server_policy.latest_sampling_times(),
            self.now,
            self.config.link_capacity,
        )
        if next_msg is None:
            return
        self.in_flight = next_msg
        self._schedule(self.now, EventType.TX_START, {"msg": next_msg})

    def _on_tx_start(self, payload: Dict[str, Any]) -> None:
        msg: Message = payload["msg"]
        if self.in_flight is not msg or not self.link_up:
            return

        self._waiting_for_link_retx = False
        msg.tx_attempts += 1
        self.stats.total_transmissions += 1
        if msg.tx_attempts > 1:
            self.stats.total_retransmissions += 1
        self.stats.total_traffic_sent += msg.size
        self.stats.total_energy += self.config.energy_per_tx

        self._token_counter += 1
        token = self._token_counter
        self._active_token = token

        tx_duration = msg.size / self.config.link_capacity
        self._log(
            "TX_START",
            node_id=msg.node_id,
            seq_num=msg.seq_num,
            attempt=msg.tx_attempts,
        )
        self._schedule(self.now + tx_duration, EventType.TX_END, {"token": token})
        self._schedule(
            self.now + self.config.retx_timeout,
            EventType.RETX_TIMEOUT,
            {"token": token},
        )

    def _on_tx_end(self, payload: Dict[str, Any]) -> None:
        token = payload["token"]
        if self.in_flight is None or token != self._active_token:
            return

        msg = self.in_flight
        data_lost = (not self.link_up) or (self.rng.random() < self.config.error_rate)
        if data_lost:
            self._log("TX_LOST", node_id=msg.node_id, seq_num=msg.seq_num)
            return

        res = self.server_policy.on_receive(msg, self.now)
        if res.accepted:
            self.stats.aoi_updates.append(
                {
                    "time": self.now,
                    "node_id": msg.node_id,
                    "seq_num": msg.seq_num,
                    "sampling_time": msg.sampling_time,
                    "age_at_arrival": self.now - msg.sampling_time,
                }
            )
            self._log(
                "SERVER_ACCEPT",
                node_id=msg.node_id,
                seq_num=msg.seq_num,
                age=round(self.now - msg.sampling_time, 6),
            )
        elif res.is_duplicate:
            self.stats.total_duplicates_at_server += 1
            self._log("SERVER_DUPLICATE", node_id=msg.node_id, seq_num=msg.seq_num)
        else:
            self._log(
                "SERVER_REJECTED",
                node_id=msg.node_id,
                seq_num=msg.seq_num,
                age=round(self.now - msg.sampling_time, 6),
            )

        ack_lost = (not self.link_up) or (
            self.rng.random() < self.config.ack_error_rate
        )
        if ack_lost:
            self._log("ACK_LOST", node_id=msg.node_id, seq_num=msg.seq_num)
            return

        self._schedule(
            self.now + self.config.ack_delay,
            EventType.ACK_RECEIVED,
            {"token": token},
        )

    def _on_ack_received(self, payload: Dict[str, Any]) -> None:
        if payload["token"] != self._active_token or self.in_flight is None:
            return
        msg = self.in_flight
        self.stats.total_acks += 1
        self._log("ACK_RECEIVED", node_id=msg.node_id, seq_num=msg.seq_num)
        self.in_flight = None
        self._active_token = None
        self._waiting_for_link_retx = False
        self._try_start_tx()

    def _on_retx_timeout(self, payload: Dict[str, Any]) -> None:
        if payload["token"] != self._active_token or self.in_flight is None:
            return
        msg = self.in_flight
        self._log(
            "RETX_TIMEOUT",
            node_id=msg.node_id,
            seq_num=msg.seq_num,
            attempt=msg.tx_attempts,
        )

        if msg.tx_attempts <= self.config.max_retransmissions:
            if self.link_up:
                self._schedule(self.now, EventType.TX_START, {"msg": msg})
            else:
                self._waiting_for_link_retx = True
        else:
            self.stats.total_expired_retx += 1
            self._log("MSG_EXPIRED", node_id=msg.node_id, seq_num=msg.seq_num)
            self.in_flight = None
            self._active_token = None
            self._waiting_for_link_retx = False
            self._try_start_tx()

    def _on_link_down(self, payload: Dict[str, Any]) -> None:
        self.link_up = False
        self._log("LINK_DOWN")

    def _on_link_up(self, payload: Dict[str, Any]) -> None:
        self.link_up = True
        self._log("LINK_UP")
        if self.in_flight is not None and self._waiting_for_link_retx:
            self._schedule(self.now, EventType.TX_START, {"msg": self.in_flight})
        else:
            self._try_start_tx()
