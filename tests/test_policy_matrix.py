import unittest
from pathlib import Path
from typing import Callable, Generic, Tuple, TypeVar

from src.cli import QUEUE_POLICIES, SERVER_POLICIES, load_config_from_json
from src.interfaces import QueuePolicy, ServerPolicy
from src.models import SimConfig
from src.reporting import SimulationReport, generate_report
from src.simulator import Simulator

Q = TypeVar("Q", bound=QueuePolicy)
S = TypeVar("S", bound=ServerPolicy)

SCENARIOS_DIR = Path(__file__).resolve().parent.parent / "scenarios"


class PolicyPairRunner(Generic[Q, S]):
    """Generic test harness for any (QueuePolicy, ServerPolicy) factory pair."""

    def __init__(
        self,
        queue_name: str,
        queue_factory: Callable[[], Q],
        server_name: str,
        server_factory: Callable[[], S],
    ) -> None:
        self.queue_name = queue_name
        self.queue_factory = queue_factory
        self.server_name = server_name
        self.server_factory = server_factory

    def run(self, config: SimConfig) -> Tuple[Simulator, SimulationReport]:
        sim = Simulator(config, self.queue_factory(), self.server_factory())
        sim.run()
        report = generate_report(sim, self.queue_name, self.server_name)
        return sim, report


class TestPolicyMatrix(unittest.TestCase):
    def test_all_registered_policies_across_scenarios(self) -> None:
        scenario_files = [
            SCENARIOS_DIR / "normal.json",
            SCENARIOS_DIR / "link_outage.json",
            SCENARIOS_DIR / "high_error.json",
            SCENARIOS_DIR / "many_sensors.json",
        ]

        for q_name, q_factory in QUEUE_POLICIES.items():
            for s_name, s_factory in SERVER_POLICIES.items():
                runner = PolicyPairRunner(q_name, q_factory, s_name, s_factory)
                reports = {}
                for path in scenario_files:
                    with self.subTest(queue=q_name, server=s_name, scenario=path.name):
                        cfg = load_config_from_json(str(path))
                        sim1, rep1 = runner.run(cfg)
                        sim2, rep2 = runner.run(cfg)
                        reports[path.name] = rep1

                        # 1. Reproducibility under identical config & seed
                        self.assertEqual(sim1.stats.trace, sim2.stats.trace)
                        self.assertEqual(rep1, rep2)

                        # 2. Energy & traffic accounting
                        self.assertAlmostEqual(
                            rep1.total_energy,
                            rep1.total_transmissions * cfg.energy_per_tx,
                        )
                        self.assertLessEqual(
                            rep1.total_retransmissions, rep1.total_transmissions
                        )

                        # 3. Server monotonicity & local_delay lower bound on age
                        last_sampling = {}
                        for upd in sim1.stats.aoi_updates:
                            nid = upd["node_id"]
                            self.assertGreaterEqual(
                                upd["age_at_arrival"], cfg.local_delay - 1e-9
                            )
                            if nid in last_sampling:
                                self.assertGreater(
                                    upd["sampling_time"], last_sampling[nid]
                                )
                            last_sampling[nid] = upd["sampling_time"]

                        # 4. Valid AoI & timely bounds
                        self.assertGreaterEqual(rep1.mean_age_overall, 0.0)
                        self.assertGreaterEqual(
                            rep1.p95_age_overall, rep1.mean_age_overall
                        )
                        self.assertGreaterEqual(rep1.timely_share, 0.0)
                        self.assertLessEqual(rep1.timely_share, 1.0)

                        # 5. Scenario-specific invariants
                        if path.name == "link_outage.json":
                            events = [e["event"] for e in sim1.stats.trace]
                            self.assertIn("LINK_DOWN", events)
                            self.assertIn("LINK_UP", events)
                            for upd in sim1.stats.aoi_updates:
                                self.assertFalse(10.0 < upd["time"] < 18.0)
                        elif path.name == "high_error.json":
                            self.assertGreater(rep1.total_retransmissions, 0)
                        elif path.name == "many_sensors.json":
                            self.assertGreater(rep1.total_dropped_queue, 0)

                with self.subTest(queue=q_name, server=s_name, check="high_error_vs_normal"):
                    self.assertGreater(
                        reports["high_error.json"].total_retransmissions,
                        reports["normal.json"].total_retransmissions,
                    )


if __name__ == "__main__":
    unittest.main()
