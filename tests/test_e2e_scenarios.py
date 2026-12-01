import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.cli import load_config_from_json, main as cli_main
from src.models import NodeConfig, SimConfig
from src.policies import FIFOPolicy, SequenceGatedServerPolicy
from src.simulator import Simulator


class TestEndToEndScenarios(unittest.TestCase):
    def test_multi_episode_online_global_state_changes(self) -> None:
        """Run a multi-node simulation across 4 episodes, mutating global state between episodes."""
        config = SimConfig(
            duration=20.0,
            nodes=[
                NodeConfig(node_id=1, period=1.5, start_time=0.0, message_size=1.0),
                NodeConfig(node_id=2, period=2.0, start_time=0.5, message_size=1.0),
            ],
            link_capacity=2.0,
            queue_size=20,
            error_rate=0.0,
            ack_error_rate=0.0,
            retx_timeout=1.5,
            max_retransmissions=3,
            energy_per_tx=1.0,
            seed=7,
        )
        sim = Simulator(config, FIFOPolicy(), SequenceGatedServerPolicy())

        # Episode 1 [0, 4]: Healthy link, error-free
        sim.run_until(4.0)
        ep1_acks = sim.stats.total_acks
        ep1_updates = len(sim.stats.aoi_updates)
        self.assertGreater(ep1_acks, 0)
        self.assertEqual(sim.stats.total_retransmissions, 0)
        self.assertEqual(sim.stats.total_duplicates_at_server, 0)

        # Episode 2 [4, 8]: Bring link DOWN online; queue should grow, no new ACKs
        sim.set_link_up(False)
        sim.run_until(8.0)
        self.assertEqual(sim.stats.total_acks, ep1_acks)
        self.assertEqual(len(sim.stats.aoi_updates), ep1_updates)
        self.assertGreater(len(sim.queue), 0)

        # Episode 3 [8, 14]: Bring link UP, but degrade link (lossy + slower)
        sim.config.error_rate = 0.4
        sim.config.ack_error_rate = 0.4
        sim.config.link_capacity = 1.0
        sim.set_link_up(True)
        sim.run_until(14.0)
        self.assertGreater(sim.stats.total_transmissions, ep1_acks)
        self.assertGreater(sim.stats.total_retransmissions, 0)

        # Verify server sampling times never rolled back across updates
        last_seen = {}
        for upd in sim.stats.aoi_updates:
            nid = upd["node_id"]
            if nid in last_seen:
                self.assertGreater(upd["sampling_time"], last_seen[nid])
            last_seen[nid] = upd["sampling_time"]

        # Episode 4 [14, 20]: Restore clean fast link and drain to completion
        sim.config.error_rate = 0.0
        sim.config.ack_error_rate = 0.0
        sim.config.link_capacity = 4.0
        sim.run()

        self.assertEqual(sim.now, 20.0)
        self.assertGreater(sim.stats.total_acks, ep1_acks)
        self.assertEqual(
            sim.stats.total_energy,
            sim.stats.total_transmissions * config.energy_per_tx,
        )

    def test_cli_end_to_end_with_json_scenario(self) -> None:
        """Load a JSON scenario and execute the full project through the CLI."""
        scenario = {
            "duration": 10.0,
            "link_capacity": 1.5,
            "queue_size": 10,
            "error_rate": 0.2,
            "ack_error_rate": 0.2,
            "ack_delay": 0.05,
            "retx_timeout": 1.5,
            "max_retransmissions": 2,
            "energy_per_tx": 1.2,
            "seed": 42,
            "link_outages": [{"start": 3.0, "end": 5.0}],
            "nodes": [
                {"node_id": 1, "period": 1.0, "start_time": 0.0, "message_size": 1.0},
                {"node_id": 2, "period": 2.5, "start_time": 0.5, "message_size": 1.0},
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "e2e.json"
            cfg_path.write_text(json.dumps(scenario), encoding="utf-8")

            loaded = load_config_from_json(str(cfg_path))
            self.assertEqual(len(loaded.link_outages), 1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_main(
                    [
                        "--config",
                        str(cfg_path),
                        "--queue-policy",
                        "fifo",
                        "--server-policy",
                        "sequence-gated",
                        "--trace",
                    ]
                )
            output = buf.getvalue()
            self.assertIn("=== Simulation Summary ===", output)
            self.assertIn("=== Event Trace ===", output)
            self.assertIn("LINK_DOWN", output)
            self.assertIn("LINK_UP", output)


if __name__ == "__main__":
    unittest.main()
