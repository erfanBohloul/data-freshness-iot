import unittest

from src.models import NodeConfig, SimConfig
from src.policies import FIFOPolicy, SequenceGatedServerPolicy
from src.simulator import Simulator


class TestBaseSimulator(unittest.TestCase):
    def test_single_node_error_free(self) -> None:
        """Single node sampling every 2.0s over 5.0s, tx_time=0.5s, no errors."""
        config = SimConfig(
            duration=5.0,
            nodes=[NodeConfig(node_id=1, period=2.0, start_time=0.0, message_size=1.0)],
            link_capacity=2.0,  # tx_duration = 1.0 / 2.0 = 0.5s
            error_rate=0.0,
            ack_error_rate=0.0,
            ack_delay=0.0,
            retx_timeout=2.0,
            energy_per_tx=1.5,
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
        stats = sim.run()

        # Samples at t = 0.0, 2.0, 4.0 -> 3 samples
        self.assertEqual(stats.total_generated, 3)
        self.assertEqual(stats.total_transmissions, 3)
        self.assertEqual(stats.total_retransmissions, 0)
        self.assertEqual(stats.total_acks, 3)
        self.assertEqual(stats.total_duplicates_at_server, 0)
        self.assertEqual(stats.total_dropped_queue, 0)
        self.assertEqual(stats.total_expired_retx, 0)
        self.assertAlmostEqual(stats.total_energy, 4.5)

        # Server accepts at t = 0.5, 2.5, 4.5, each with age_at_arrival = 0.5
        self.assertEqual(len(stats.aoi_updates), 3)
        self.assertEqual([u["time"] for u in stats.aoi_updates], [0.5, 2.5, 4.5])
        self.assertEqual([u["seq_num"] for u in stats.aoi_updates], [1, 2, 3])
        for u in stats.aoi_updates:
            self.assertAlmostEqual(u["age_at_arrival"], 0.5)


if __name__ == "__main__":
    unittest.main()
