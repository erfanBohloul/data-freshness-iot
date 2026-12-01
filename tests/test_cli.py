import json
import tempfile
import unittest
from pathlib import Path

from src.cli import load_config_from_json
from src.models import NodeConfig, SimConfig
from src.policies import FIFOPolicy, SequenceGatedServerPolicy
from src.simulator import Simulator


class TestCLIAndStepping(unittest.TestCase):
    def test_step_and_online_link_toggle(self) -> None:
        config = SimConfig(
            duration=6.0,
            nodes=[NodeConfig(node_id=1, period=2.0, start_time=0.0, message_size=1.0)],
            link_capacity=2.0,
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())
        sim.run_until(1.0)
        self.assertEqual(sim.stats.total_acks, 1)

        # Bring link down online before t=2.0 sample
        sim.set_link_up(False)
        self.assertFalse(sim.link_up)

        sim.run_until(3.0)
        # Sample at 2.0 should be queued, not ACKed while link is down
        self.assertEqual(len(sim.queue), 1)
        self.assertEqual(sim.stats.total_acks, 1)

        # Bring link back up online
        sim.set_link_up(True)
        sim.run()
        self.assertEqual(sim.stats.total_acks, 3)

    def test_load_config_from_json(self) -> None:
        payload = {
            "duration": 10.0,
            "link_capacity": 2.0,
            "error_rate": 0.1,
            "seed": 99,
            "nodes": [{"node_id": 1, "period": 2.5}],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "scenario.json"
            cfg_path.write_text(json.dumps(payload), encoding="utf-8")
            cfg = load_config_from_json(str(cfg_path))

        self.assertEqual(cfg.duration, 10.0)
        self.assertEqual(cfg.link_capacity, 2.0)
        self.assertEqual(cfg.seed, 99)
        self.assertEqual(len(cfg.nodes), 1)
        self.assertEqual(cfg.nodes[0].period, 2.5)


if __name__ == "__main__":
    unittest.main()
