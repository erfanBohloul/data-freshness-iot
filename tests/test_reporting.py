import json
import tempfile
import unittest
from pathlib import Path

from src.models import NodeConfig, SimConfig
from src.policies import FIFOPolicy, SequenceGatedServerPolicy
from src.reporting import compute_mean_and_p95_age, generate_report, save_report
from src.simulator import Simulator


class TestReporting(unittest.TestCase):
    def test_exact_mean_and_p95_sawtooth_aoi(self) -> None:
        """Hand-verified single-node error-free AoI:
        start=0, duration=4, samples at 0, 2; tx_duration=0.5 -> arrivals at 0.5, 2.5.
        Intervals:
          [0.0, 0.5]: age 0.0 -> 0.5 (area = 0.125, len = 0.5)
          [0.5, 2.5]: age 0.5 -> 2.5 (area = 3.0,   len = 2.0)
          [2.5, 4.0]: age 0.5 -> 2.0 (area = 1.875, len = 1.5)
        Total area = 5.0 over T = 4.0 -> mean AoI = 1.25.
        """
        updates = [
            {"time": 0.5, "sampling_time": 0.0},
            {"time": 2.5, "sampling_time": 2.0},
        ]
        mean_age, p95_age = compute_mean_and_p95_age(0.0, 4.0, updates)
        self.assertAlmostEqual(mean_age, 1.25, places=6)
        # 95% of 4.0 is 3.8s -> 0.2s below max; only [2.5, 4.0] goes up to 2.0, [0.5, 2.5] goes up to 2.5
        # For x in [2.0, 2.5], covered = 0.5 + (x - 0.5) + 1.5 = x + 1.5 = 3.8 -> x = 2.3
        self.assertAlmostEqual(p95_age, 2.3, places=6)

    def test_generate_and_save_report(self) -> None:
        config = SimConfig(
            duration=6.0,
            nodes=[
                NodeConfig(node_id=1, period=2.0, start_time=0.0, message_size=1.0),
                NodeConfig(node_id=2, period=3.0, start_time=0.5, message_size=2.0),
            ],
            link_capacity=2.0,
            energy_per_tx=1.5,
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
        sim.run()

        report = generate_report(sim, queue_policy_name="fifo", server_policy_name="sequence-gated")
        self.assertEqual(report.queue_policy, "fifo")
        self.assertEqual(len(report.nodes), 2)
        self.assertEqual(report.total_traffic_sent, 1.0 * 4 + 2.0 * 2)
        self.assertAlmostEqual(report.total_energy, 6 * 1.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_report(report, sim.stats.trace, tmpdir)
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["txt"].exists())
            self.assertTrue(paths["csv"].exists())

            loaded = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(loaded["queue_policy"], "fifo")
            self.assertEqual(len(loaded["nodes"]), 2)


if __name__ == "__main__":
    unittest.main()
