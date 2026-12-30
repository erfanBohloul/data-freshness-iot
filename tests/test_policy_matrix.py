import contextlib
import io
import unittest
from pathlib import Path

from src.cli import QUEUE_POLICIES, SERVER_POLICIES, load_config_from_json, main as cli_main
from src.experiments import PolicyPairRunner, run_policy_matrix

SCENARIOS_DIR = Path(__file__).resolve().parent.parent / "scenarios"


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

    def test_run_policy_matrix_and_cli_compare_matrix(self) -> None:
        cfg_path = SCENARIOS_DIR / "link_outage.json"
        cfg = load_config_from_json(str(cfg_path))
        matrix_df, runs = run_policy_matrix(cfg, scenario_name="link_outage")

        expected_count = len(QUEUE_POLICIES) * len(SERVER_POLICIES)
        self.assertEqual(len(matrix_df), expected_count)
        self.assertEqual(len(runs), expected_count)
        expected_pairs = {
            (q_name, s_name)
            for q_name in QUEUE_POLICIES
            for s_name in SERVER_POLICIES
        }
        actual_pairs = set(zip(matrix_df["queue_policy"], matrix_df["server_policy"]))
        self.assertEqual(actual_pairs, expected_pairs)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli_main(["--config", str(cfg_path), "--compare-matrix"])
        output = buf.getvalue()
        self.assertIn("=== Queue x Server Policy Matrix ===", output)
        self.assertIn("=== Mean AoI Cross-Reference Pivot ===", output)
        for s_name in SERVER_POLICIES:
            self.assertIn(s_name, output)

    def test_compound_scenarios_matrix_invariants(self) -> None:
        compound_files = sorted(SCENARIOS_DIR.glob("compound_*.json"))
        self.assertEqual(len(compound_files), 4)
        expected_pairs = len(QUEUE_POLICIES) * len(SERVER_POLICIES)

        for path in compound_files:
            with self.subTest(scenario=path.name):
                cfg = load_config_from_json(str(path))
                matrix_df, _ = run_policy_matrix(cfg, scenario_name=path.stem)
                self.assertEqual(len(matrix_df), expected_pairs)
                for _, row in matrix_df.iterrows():
                    self.assertGreaterEqual(row["mean_age_overall"], 0.0)
                    self.assertGreaterEqual(row["p95_age_overall"], row["mean_age_overall"])
                    self.assertAlmostEqual(
                        row["total_energy"],
                        row["total_transmissions"] * cfg.energy_per_tx,
                    )
                    self.assertGreaterEqual(row["timely_share"], 0.0)
                    self.assertLessEqual(row["timely_share"], 1.0)


if __name__ == "__main__":
    unittest.main()
