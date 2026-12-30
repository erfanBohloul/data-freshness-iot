from typing import Dict, List, Optional

from .interfaces import EnqueueResult, QueuePolicy, ServerPolicy, ServerReceiveResult
from .models import Message


def _drop_tail_enqueue(
    msg: Message,
    queue: List[Message],
    max_queue_size: Optional[int],
) -> EnqueueResult:
    """Admit msg into queue using drop-tail capacity enforcement."""
    if max_queue_size is not None and len(queue) >= max_queue_size:
        return EnqueueResult(accepted=False, dropped_messages=[msg])
    queue.append(msg)
    return EnqueueResult(accepted=True)


class FIFOPolicy(QueuePolicy):
    """Baseline FIFO queue policy (send all samples, drop-tail when full)."""

    def enqueue(
        self,
        msg: Message,
        queue: List[Message],
        max_queue_size: Optional[int],
        now: float,
    ) -> EnqueueResult:
        return _drop_tail_enqueue(msg, queue, max_queue_size)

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


class ReplaceOlderPolicy(QueuePolicy):
    """Queue policy that replaces older queued samples from the same node."""

    def enqueue(
        self,
        msg: Message,
        queue: List[Message],
        max_queue_size: Optional[int],
        now: float,
    ) -> EnqueueResult:
        same_node = [m for m in queue if m.node_id == msg.node_id]
        if same_node:
            if any(m.seq_num >= msg.seq_num for m in same_node):
                return EnqueueResult(accepted=False, dropped_messages=[msg])
            replaced = [m for m in same_node if m.seq_num < msg.seq_num]
            queue[:] = [m for m in queue if m.node_id != msg.node_id]
            queue.append(msg)
            return EnqueueResult(accepted=True, dropped_messages=replaced)
        return _drop_tail_enqueue(msg, queue, max_queue_size)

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


class MaxAgeReductionPolicy(QueuePolicy):
    """Greedy AoI-optimal selection maximizing predicted age reduction at the server."""

    def enqueue(
        self,
        msg: Message,
        queue: List[Message],
        max_queue_size: Optional[int],
        now: float,
    ) -> EnqueueResult:
        return _drop_tail_enqueue(msg, queue, max_queue_size)

    def select_next(
        self,
        queue: List[Message],
        server_state: Dict[int, float],
        now: float,
        link_capacity: float,
    ) -> Optional[Message]:
        if not queue:
            return None
        best_idx = max(
            range(len(queue)),
            key=lambda idx: (
                queue[idx].sampling_time - server_state.get(queue[idx].node_id, 0.0),
                -idx,
            ),
        )
        return queue.pop(best_idx)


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


class TimestampGatedServerPolicy(ServerPolicy):
    """Accepts a message only if its sampling_time is strictly newer than the last accepted one."""

    def __init__(self) -> None:
        self._last_seq: Dict[int, int] = {}
        self._last_sampling_time: Dict[int, float] = {}

    def on_receive(self, msg: Message, now: float) -> ServerReceiveResult:
        prev_seq = self._last_seq.get(msg.node_id, -1)
        prev_sampling = self._last_sampling_time.get(msg.node_id)
        if prev_sampling is None or msg.sampling_time > prev_sampling:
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
            last_sampling_time=prev_sampling,
        )

    def latest_sampling_times(self) -> Dict[int, float]:
        return dict(self._last_sampling_time)


class MaxAgeThresholdServerPolicy(ServerPolicy):
    """Accepts newer messages only when their arrival age does not exceed max_age."""

    def __init__(self, max_age: float = 5.0) -> None:
        self.max_age = max_age
        self._last_seq: Dict[int, int] = {}
        self._last_sampling_time: Dict[int, float] = {}

    def on_receive(self, msg: Message, now: float) -> ServerReceiveResult:
        prev_seq = self._last_seq.get(msg.node_id, -1)
        prev_sampling = self._last_sampling_time.get(msg.node_id)
        if prev_sampling is not None and (
            msg.seq_num <= prev_seq or msg.sampling_time <= prev_sampling
        ):
            return ServerReceiveResult(
                accepted=False,
                is_duplicate=True,
                last_seq=prev_seq,
                last_sampling_time=prev_sampling,
            )

        if now - msg.sampling_time > self.max_age:
            return ServerReceiveResult(
                accepted=False,
                is_duplicate=False,
                last_seq=prev_seq,
                last_sampling_time=prev_sampling,
            )

        self._last_seq[msg.node_id] = msg.seq_num
        self._last_sampling_time[msg.node_id] = msg.sampling_time
        return ServerReceiveResult(
            accepted=True,
            is_duplicate=False,
            last_seq=msg.seq_num,
            last_sampling_time=msg.sampling_time,
        )

    def latest_sampling_times(self) -> Dict[int, float]:
        return dict(self._last_sampling_time)


class MinUpdateIntervalServerPolicy(ServerPolicy):
    """Rate-limits server acceptance per node while maintaining strict monotonicity."""

    def __init__(self, min_interval: float = 1.0) -> None:
        self.min_interval = min_interval
        self._last_seq: Dict[int, int] = {}
        self._last_sampling_time: Dict[int, float] = {}
        self._last_accept_time: Dict[int, float] = {}

    def on_receive(self, msg: Message, now: float) -> ServerReceiveResult:
        prev_seq = self._last_seq.get(msg.node_id, -1)
        prev_sampling = self._last_sampling_time.get(msg.node_id)
        if prev_sampling is not None and (
            msg.seq_num <= prev_seq or msg.sampling_time <= prev_sampling
        ):
            return ServerReceiveResult(
                accepted=False,
                is_duplicate=True,
                last_seq=prev_seq,
                last_sampling_time=prev_sampling,
            )

        last_accept = self._last_accept_time.get(msg.node_id)
        if last_accept is not None and now - last_accept < self.min_interval:
            return ServerReceiveResult(
                accepted=False,
                is_duplicate=False,
                last_seq=prev_seq,
                last_sampling_time=prev_sampling,
            )

        self._last_seq[msg.node_id] = msg.seq_num
        self._last_sampling_time[msg.node_id] = msg.sampling_time
        self._last_accept_time[msg.node_id] = now
        return ServerReceiveResult(
            accepted=True,
            is_duplicate=False,
            last_seq=msg.seq_num,
            last_sampling_time=msg.sampling_time,
        )

    def latest_sampling_times(self) -> Dict[int, float]:
        return dict(self._last_sampling_time)
