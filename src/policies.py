from typing import Dict, List, Optional

from .interfaces import EnqueueResult, QueuePolicy, ServerPolicy, ServerReceiveResult
from .models import Message


class FIFOPolicy(QueuePolicy):
    """Baseline FIFO queue policy (send all samples, drop-tail when full)."""

    def enqueue(
        self,
        msg: Message,
        queue: List[Message],
        max_queue_size: Optional[int],
        now: float,
    ) -> EnqueueResult:
        if max_queue_size is not None and len(queue) >= max_queue_size:
            return EnqueueResult(accepted=False, dropped_messages=[msg])
        queue.append(msg)
        return EnqueueResult(accepted=True)

    def select_next(
        self,
        queue: List[Message],
        server_state: Dict[int, float],
        now: float,
        link_capacity: float,
    ) -> Optional[Message]:
        if not queue:
            return None
        return queue.pop(0)


class SequenceGatedServerPolicy(ServerPolicy):
    """Accepts a message only if its sequence number is newer than the last accepted one."""

    def __init__(self) -> None:
        self._last_seq: Dict[int, int] = {}
        self._last_sampling_time: Dict[int, float] = {}

    def on_receive(self, msg: Message, now: float) -> ServerReceiveResult:
        prev_seq = self._last_seq.get(msg.node_id, -1)
        if msg.seq_num > prev_seq:
            self._last_seq[msg.node_id] = msg.seq_num
            self._last_sampling_time[msg.node_id] = msg.sampling_time
            return ServerReceiveResult(
                accepted=True,
                is_duplicate=False,
                last_seq=msg.seq_num,
                last_sampling_time=msg.sampling_time,
            )

        return ServerReceiveResult(
            accepted=False,
            is_duplicate=True,
            last_seq=prev_seq,
            last_sampling_time=self._last_sampling_time.get(msg.node_id),
        )

    def latest_sampling_times(self) -> Dict[int, float]:
        return dict(self._last_sampling_time)
