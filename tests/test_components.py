import unittest

from src.models import Message, NodeConfig, SimConfig
from src.policies import (
    FIFOPolicy,
    MaxAgeThresholdServerPolicy,
    MinUpdateIntervalServerPolicy,
    SequenceGatedServerPolicy,
    TimestampGatedServerPolicy,
)
from src.simulator import Simulator


class TestFIFOPolicy(unittest.TestCase):
    def test_fifo_order_and_drop_tail(self) -> None:
        policy = FIFOPolicy()
        queue = []
        m1 = Message(node_id=1, seq_num=1, sampling_time=0.0)
        m2 = Message(node_id=1, seq_num=2, sampling_time=1.0)
        m3 = Message(node_id=2, seq_num=1, sampling_time=1.5)

        r1 = policy.enqueue(m1, queue, max_queue_size=2, now=0.0)
        r2 = policy.enqueue(m2, queue, max_queue_size=2, now=1.0)
        r3 = policy.enqueue(m3, queue, max_queue_size=2, now=1.5)

        self.assertTrue(r1.accepted)
        self.assertTrue(r2.accepted)
        self.assertFalse(r3.accepted)
        self.assertEqual(r3.dropped_messages, [m3])
        self.assertEqual(len(queue), 2)

        self.assertIs(policy.select_next(queue, {}, now=2.0, link_capacity=1.0), m1)
        self.assertIs(policy.select_next(queue, {}, now=3.0, link_capacity=1.0), m2)
        self.assertIsNone(policy.select_next(queue, {}, now=4.0, link_capacity=1.0))


class TestSequenceGatedServerPolicy(unittest.TestCase):
    def test_accepts_newer_and_logs_duplicates_without_rollback(self) -> None:
        server = SequenceGatedServerPolicy()
        m1 = Message(node_id=1, seq_num=1, sampling_time=1.0)
        m2 = Message(node_id=1, seq_num=2, sampling_time=3.0)
        m_dup = Message(node_id=1, seq_num=2, sampling_time=3.0)
        m_old = Message(node_id=1, seq_num=1, sampling_time=1.0)

        res1 = server.on_receive(m1, now=1.5)
        self.assertTrue(res1.accepted)
        self.assertFalse(res1.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 1.0})

        res2 = server.on_receive(m2, now=3.5)
        self.assertTrue(res2.accepted)
        self.assertEqual(server.latest_sampling_times(), {1: 3.0})

        res_dup = server.on_receive(m_dup, now=4.0)
        self.assertFalse(res_dup.accepted)
        self.assertTrue(res_dup.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 3.0})

        res_old = server.on_receive(m_old, now=4.5)
        self.assertFalse(res_old.accepted)
        self.assertTrue(res_old.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 3.0})


class TestTimestampGatedServerPolicy(unittest.TestCase):
    def test_accepts_strictly_newer_timestamp_and_rejects_duplicates_without_rollback(self) -> None:
        server = TimestampGatedServerPolicy()
        m1 = Message(node_id=1, seq_num=10, sampling_time=1.0)
        # Same seq_num as m1, but strictly newer sampling_time
        m2 = Message(node_id=1, seq_num=10, sampling_time=2.5)
        m_equal = Message(node_id=1, seq_num=11, sampling_time=2.5)
        m_older = Message(node_id=1, seq_num=12, sampling_time=1.5)

        r1 = server.on_receive(m1, now=1.2)
        self.assertTrue(r1.accepted)
        self.assertFalse(r1.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 1.0})

        r2 = server.on_receive(m2, now=2.7)
        self.assertTrue(r2.accepted)
        self.assertFalse(r2.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 2.5})

        r_eq = server.on_receive(m_equal, now=3.0)
        self.assertFalse(r_eq.accepted)
        self.assertTrue(r_eq.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 2.5})

        r_old = server.on_receive(m_older, now=3.5)
        self.assertFalse(r_old.accepted)
        self.assertTrue(r_old.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 2.5})


class TestMaxAgeThresholdServerPolicy(unittest.TestCase):
    def test_accepts_fresh_rejects_stale_and_duplicates_without_rollback(self) -> None:
        server = MaxAgeThresholdServerPolicy(max_age=2.0)
        m1 = Message(node_id=1, seq_num=1, sampling_time=1.0)
        m_stale = Message(node_id=1, seq_num=2, sampling_time=2.0)
        m_dup = Message(node_id=1, seq_num=1, sampling_time=1.0)
        m_fresh = Message(node_id=1, seq_num=3, sampling_time=4.5)

        r1 = server.on_receive(m1, now=2.5)  # age = 1.5 <= 2.0
        self.assertTrue(r1.accepted)
        self.assertEqual(server.latest_sampling_times(), {1: 1.0})

        r_stale = server.on_receive(m_stale, now=5.0)  # age = 3.0 > 2.0
        self.assertFalse(r_stale.accepted)
        self.assertFalse(r_stale.is_duplicate)
        self.assertEqual(r_stale.last_seq, 1)
        self.assertEqual(server.latest_sampling_times(), {1: 1.0})

        r_dup = server.on_receive(m_dup, now=5.1)
        self.assertFalse(r_dup.accepted)
        self.assertTrue(r_dup.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 1.0})

        r_fresh = server.on_receive(m_fresh, now=6.5)  # age = 2.0 <= 2.0
        self.assertTrue(r_fresh.accepted)
        self.assertEqual(server.latest_sampling_times(), {1: 4.5})

    def test_simulator_logs_server_rejected_and_acks_stale_packet(self) -> None:
        config = SimConfig(
            duration=10.0,
            nodes=[NodeConfig(node_id=1, period=10.0, start_time=0.0, message_size=1.0)],
            local_delay=3.0,
            link_capacity=1.0,  # arrives at t=4.0 with age=4.0 > max_age=2.0
            error_rate=0.0,
            ack_error_rate=0.0,
        )
        sim = Simulator(config, FIFOPolicy(), MaxAgeThresholdServerPolicy(max_age=2.0))
        stats = sim.run()

        events = [e["event"] for e in stats.trace]
        self.assertIn("SERVER_REJECTED", events)
        self.assertNotIn("SERVER_DUPLICATE", events)
        self.assertEqual(stats.total_duplicates_at_server, 0)
        self.assertEqual(stats.total_acks, 1)
        self.assertEqual(len(stats.aoi_updates), 0)


class TestMinUpdateIntervalServerPolicy(unittest.TestCase):
    def test_rate_limits_updates_and_rejects_duplicates_without_rollback(self) -> None:
        server = MinUpdateIntervalServerPolicy(min_interval=2.0)
        m1 = Message(node_id=1, seq_num=1, sampling_time=0.0)
        m_early = Message(node_id=1, seq_num=2, sampling_time=1.0)
        m_dup = Message(node_id=1, seq_num=1, sampling_time=0.0)
        m_ok = Message(node_id=1, seq_num=3, sampling_time=2.5)

        r1 = server.on_receive(m1, now=1.0)
        self.assertTrue(r1.accepted)
        self.assertEqual(server.latest_sampling_times(), {1: 0.0})

        r_early = server.on_receive(m_early, now=2.5)  # 2.5 - 1.0 = 1.5 < 2.0
        self.assertFalse(r_early.accepted)
        self.assertFalse(r_early.is_duplicate)
        self.assertEqual(r_early.last_seq, 1)
        self.assertEqual(server.latest_sampling_times(), {1: 0.0})

        r_dup = server.on_receive(m_dup, now=2.6)
        self.assertFalse(r_dup.accepted)
        self.assertTrue(r_dup.is_duplicate)
        self.assertEqual(server.latest_sampling_times(), {1: 0.0})

        r_ok = server.on_receive(m_ok, now=3.0)  # 3.0 - 1.0 = 2.0 >= 2.0
        self.assertTrue(r_ok.accepted)
        self.assertEqual(server.latest_sampling_times(), {1: 2.5})


class TestSimulatorBehaviors(unittest.TestCase):
    def test_ack_loss_triggers_retx_and_server_duplicate_without_rollback(self) -> None:
        """If ACK is always lost, server receives duplicates and message expires after budget."""
        config = SimConfig(
            duration=10.0,
            nodes=[NodeConfig(node_id=1, period=20.0, start_time=0.0, message_size=1.0)],
            link_capacity=2.0,  # tx_duration = 0.5s
            error_rate=0.0,
            ack_error_rate=1.0,  # ACK always lost
            retx_timeout=1.0,
            max_retransmissions=2,  # 1 initial + 2 retries = 3 attempts
            energy_per_tx=2.0,
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
        stats = sim.run()

        self.assertEqual(stats.total_generated, 1)
        self.assertEqual(stats.total_transmissions, 3)
        self.assertEqual(stats.total_retransmissions, 2)
        self.assertEqual(stats.total_acks, 0)
        self.assertEqual(stats.total_duplicates_at_server, 2)
        self.assertEqual(stats.total_expired_retx, 1)
        self.assertAlmostEqual(stats.total_energy, 6.0)
        # Only the first reception updates AoI
        self.assertEqual(len(stats.aoi_updates), 1)
        self.assertAlmostEqual(stats.aoi_updates[0]["time"], 0.5)

    def test_data_loss_exhausts_retx_budget(self) -> None:
        config = SimConfig(
            duration=10.0,
            nodes=[NodeConfig(node_id=1, period=20.0, start_time=0.0, message_size=1.0)],
            link_capacity=2.0,
            error_rate=1.0,  # Data always lost
            ack_error_rate=0.0,
            retx_timeout=1.0,
            max_retransmissions=1,  # 1 initial + 1 retry = 2 attempts
            energy_per_tx=1.0,
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
        stats = sim.run()

        self.assertEqual(stats.total_transmissions, 2)
        self.assertEqual(stats.total_retransmissions, 1)
        self.assertEqual(stats.total_expired_retx, 1)
        self.assertEqual(len(stats.aoi_updates), 0)

    def test_link_outage_pauses_and_resumes_transmission(self) -> None:
        config = SimConfig(
            duration=5.5,
            nodes=[NodeConfig(node_id=1, period=2.0, start_time=0.0, message_size=1.0)],
            link_capacity=2.0,  # tx_duration = 0.5s
            error_rate=0.0,
            ack_error_rate=0.0,
            retx_timeout=1.0,
            max_retransmissions=3,
            link_outages=[{"start": 1.0, "end": 3.5}],
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
        stats = sim.run()

        # Sample at 0.0 -> accepted at 0.5 (before outage)
        # Sample at 2.0 -> queued during outage, transmitted at 3.5 -> accepted at 4.0
        # Sample at 4.0 -> queued while 2.0 is in-flight, transmitted at 4.0 -> accepted at 4.5
        self.assertEqual(stats.total_generated, 3)
        self.assertEqual(stats.total_acks, 3)
        self.assertEqual(stats.total_retransmissions, 0)
        self.assertEqual([u["time"] for u in stats.aoi_updates], [0.5, 4.0, 4.5])

    def test_deterministic_with_same_seed(self) -> None:
        def run_once() -> list:
            config = SimConfig(
                duration=15.0,
                nodes=[
                    NodeConfig(node_id=1, period=1.5, start_time=0.0),
                    NodeConfig(node_id=2, period=2.3, start_time=0.2),
                ],
                link_capacity=2.0,
                error_rate=0.3,
                ack_error_rate=0.2,
                retx_timeout=1.2,
                max_retransmissions=3,
                seed=12345,
            )
            sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
            return sim.run().trace

        self.assertEqual(run_once(), run_once())


if __name__ == "__main__":
    unittest.main()
