import argparse
import copy
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Generic, List, Optional, Tuple, TypeVar

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .cli import QUEUE_POLICIES, SERVER_POLICIES, load_config_from_json
from .interfaces import QueuePolicy, ServerPolicy
from .models import SimConfig
from .plotting import (
    plot_aoi_timeseries,
    plot_freshness_cost_tradeoff,
    plot_policy_matrix_heatmap,
    plot_sensitivity,
)
from .reporting import SimulationReport, generate_report, save_report
from .simulator import Simulator

Q = TypeVar("Q", bound=QueuePolicy)
S = TypeVar("S", bound=ServerPolicy)


class PolicyPairRunner(Generic[Q, S]):
    """Generic runner for any (QueuePolicy, ServerPolicy) factory pair."""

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

    def run(self, config: SimConfig) -> Tuple[Simulator[Q, S], SimulationReport]:
        sim: Simulator[Q, S] = Simulator(
            copy.deepcopy(config),
            self.queue_factory(),
            self.server_factory(),
        )
        sim.run()
        report = generate_report(sim, self.queue_name, self.server_name)
        return sim, report


def run_policy_matrix(
    config: SimConfig,
    scenario_name: str,
    queue_policies: Optional[Dict[str, Callable[[], QueuePolicy]]] = None,
    server_policies: Optional[Dict[str, Callable[[], ServerPolicy]]] = None,
    out_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], Simulator[QueuePolicy, ServerPolicy]]]:
    """Cross-reference all (queue_policy, server_policy) pairs on the same SimConfig."""
    q_policies = queue_policies or QUEUE_POLICIES
    s_policies = server_policies or SERVER_POLICIES

    rows: List[Dict[str, object]] = []
    runs: Dict[Tuple[str, str], Simulator[QueuePolicy, ServerPolicy]] = {}

    for q_name, q_factory in q_policies.items():
        for s_name, s_factory in s_policies.items():
            runner = PolicyPairRunner(q_name, q_factory, s_name, s_factory)
            sim, report = runner.run(config)
            runs[(q_name, s_name)] = sim

            if out_dir is not None:
                save_report(
                    report,
                    sim.stats.trace,
                    str(Path(out_dir) / scenario_name / f"{q_name}__{s_name}"),
                )

            row = asdict(report)
            row.pop("nodes", None)
            row["scenario"] = scenario_name
            rows.append(row)

    return pd.DataFrame(rows), runs


def run_policy_comparison(
    config: SimConfig,
    scenario_name: str,
    queue_policies: Optional[Dict[str, Callable[[], QueuePolicy]]] = None,
    server_policy_name: str = "sequence-gated",
    out_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Simulator]]:
    """Run all queue policies on the exact same SimConfig and collect comparison metrics."""
    policies = queue_policies or QUEUE_POLICIES
    server_factory: Callable[[], ServerPolicy] = SERVER_POLICIES[server_policy_name]

    rows: List[Dict[str, object]] = []
    runs: Dict[str, Simulator] = {}

    for q_name, q_factory in policies.items():
        sim = Simulator(copy.deepcopy(config), q_factory(), server_factory())
        sim.run()
        runs[q_name] = sim

        report = generate_report(sim, q_name, server_policy_name)
        if out_dir is not None:
            save_report(
                report,
                sim.stats.trace,
                str(Path(out_dir) / scenario_name / q_name),
            )

        row = asdict(report)
        row.pop("nodes", None)
        row["scenario"] = scenario_name
        rows.append(row)

    return pd.DataFrame(rows), runs


def run_sensitivity_sweeps(
    base_config: SimConfig,
    out_dir: str,
) -> Dict[str, pd.DataFrame]:
    """Run sensitivity sweeps over generation period scale, link capacity, and error rate."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results: Dict[str, pd.DataFrame] = {}

    # 1. Data generation period scale (lower scale = higher sampling rate)
    period_frames: List[pd.DataFrame] = []
    for scale in [0.6, 0.8, 1.0, 1.5, 2.0]:
        cfg = copy.deepcopy(base_config)
        for node in cfg.nodes:
            node.period = round(node.period * scale, 4)
        df, _ = run_policy_comparison(cfg, f"period_x{scale}")
        df["period_scale"] = scale
        period_frames.append(df)
    period_df = pd.concat(period_frames, ignore_index=True)
    period_df.to_csv(out_path / "sensitivity_period.csv", index=False)
    plot_sensitivity(
        period_df,
        param_col="period_scale",
        xlabel="Sampling Period Scale Factor (smaller = faster generation)",
        out_path=str(out_path / "sensitivity_period.png"),
        title="Sensitivity to Data Generation Rate",
    )
    results["period"] = period_df

    # 2. Link capacity sweep
    cap_frames: List[pd.DataFrame] = []
    for cap in [0.75, 1.0, 1.5, 2.0, 3.0]:
        cfg = copy.deepcopy(base_config)
        cfg.link_capacity = cap
        df, _ = run_policy_comparison(cfg, f"cap_{cap}")
        df["link_capacity"] = cap
        cap_frames.append(df)
    cap_df = pd.concat(cap_frames, ignore_index=True)
    cap_df.to_csv(out_path / "sensitivity_capacity.csv", index=False)
    plot_sensitivity(
        cap_df,
        param_col="link_capacity",
        xlabel="Link Capacity (size units / s)",
        out_path=str(out_path / "sensitivity_capacity.png"),
        title="Sensitivity to Link Capacity",
    )
    results["capacity"] = cap_df

    # 3. Error rate sweep
    err_frames: List[pd.DataFrame] = []
    for err in [0.0, 0.1, 0.2, 0.35, 0.5]:
        cfg = copy.deepcopy(base_config)
        cfg.error_rate = err
        df, _ = run_policy_comparison(cfg, f"err_{err}")
        df["error_rate"] = err
        err_frames.append(df)
    err_df = pd.concat(err_frames, ignore_index=True)
    err_df.to_csv(out_path / "sensitivity_error_rate.csv", index=False)
    plot_sensitivity(
        err_df,
        param_col="error_rate",
        xlabel="Data Packet Error Rate",
        out_path=str(out_path / "sensitivity_error_rate.png"),
        title="Sensitivity to Packet Error Rate",
    )
    results["error_rate"] = err_df

    return results


def run_hyperparameter_study(
    base_config: SimConfig,
    out_dir: str,
) -> Dict[str, pd.DataFrame]:
    """Run targeted hyperparameter sweeps for queue_size, max_retransmissions, ack_error_rate, and local_delay."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results: Dict[str, pd.DataFrame] = {}

    # 1. Queue size sweep across all queue policies
    q_frames: List[pd.DataFrame] = []
    for q_size in [2, 4, 8, 15, 30]:
        cfg = copy.deepcopy(base_config)
        cfg.queue_size = q_size
        df, _ = run_policy_comparison(cfg, f"qsize_{q_size}")
        df["queue_size"] = q_size
        q_frames.append(df)
    q_df = pd.concat(q_frames, ignore_index=True)
    q_df.to_csv(out_path / "hp_queue_size.csv", index=False)
    plot_sensitivity(
        q_df,
        param_col="queue_size",
        xlabel="Gateway Queue Size (messages)",
        out_path=str(out_path / "hp_queue_size.png"),
        title="Hyperparameter Sweep: Queue Size",
    )
    results["queue_size"] = q_df

    # 2. Retransmission budget sweep across all queue policies
    r_frames: List[pd.DataFrame] = []
    for max_retx in [0, 1, 2, 3, 5]:
        cfg = copy.deepcopy(base_config)
        cfg.max_retransmissions = max_retx
        df, _ = run_policy_comparison(cfg, f"retx_{max_retx}")
        df["max_retransmissions"] = max_retx
        r_frames.append(df)
    r_df = pd.concat(r_frames, ignore_index=True)
    r_df.to_csv(out_path / "hp_max_retransmissions.csv", index=False)
    plot_sensitivity(
        r_df,
        param_col="max_retransmissions",
        xlabel="Max Retransmissions",
        out_path=str(out_path / "hp_max_retransmissions.png"),
        title="Hyperparameter Sweep: Max Retransmissions",
    )
    results["max_retransmissions"] = r_df

    # 3. ACK error rate sweep across all queue policies
    a_frames: List[pd.DataFrame] = []
    for ack_err in [0.0, 0.1, 0.25, 0.4, 0.6]:
        cfg = copy.deepcopy(base_config)
        cfg.ack_error_rate = ack_err
        df, _ = run_policy_comparison(cfg, f"ackerr_{ack_err}")
        df["ack_error_rate"] = ack_err
        a_frames.append(df)
    a_df = pd.concat(a_frames, ignore_index=True)
    a_df.to_csv(out_path / "hp_ack_error_rate.csv", index=False)
    plot_sensitivity(
        a_df,
        param_col="ack_error_rate",
        xlabel="ACK Packet Error Rate",
        out_path=str(out_path / "hp_ack_error_rate.png"),
        title="Hyperparameter Sweep: ACK Error Rate",
    )
    results["ack_error_rate"] = a_df

    # 4. Local delay sweep across all server policies (with replace-older queue)
    d_frames: List[pd.DataFrame] = []
    replace_only = {"replace-older": QUEUE_POLICIES["replace-older"]}
    for delay in [0.0, 0.5, 1.5, 3.0, 4.5]:
        cfg = copy.deepcopy(base_config)
        cfg.local_delay = delay
        df, _ = run_policy_matrix(
            cfg,
            scenario_name=f"delay_{delay}",
            queue_policies=replace_only,
            server_policies=SERVER_POLICIES,
        )
        df["local_delay"] = delay
        d_frames.append(df)
    d_df = pd.concat(d_frames, ignore_index=True)
    d_df.to_csv(out_path / "hp_local_delay_by_server.csv", index=False)
    plot_sensitivity(
        d_df,
        param_col="local_delay",
        xlabel="Local Delay (s)",
        out_path=str(out_path / "hp_local_delay_by_server.png"),
        title="Hyperparameter Sweep: Local Delay by Server Policy (replace-older)",
        group_col="server_policy",
    )
    results["local_delay"] = d_df

    return results


def run_all_scenarios(
    scenarios_dir: str = "scenarios",
    out_dir: str = "results",
) -> pd.DataFrame:
    """Run all JSON scenarios across all policies, save tables, and generate plots."""
    scenarios_path = Path(scenarios_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    matrix_frames: List[pd.DataFrame] = []
    outage_runs: Optional[Tuple[SimConfig, Dict[str, Simulator[QueuePolicy, ServerPolicy]]]] = None
    sensitivity_base: Optional[SimConfig] = None

    for json_file in sorted(scenarios_path.glob("*.json")):
        cfg = load_config_from_json(str(json_file))
        df, runs = run_policy_matrix(cfg, json_file.stem, out_dir=out_dir)
        matrix_frames.append(df)
        if cfg.link_outages and outage_runs is None:
            seq_runs = {
                q_name: sim
                for (q_name, s_name), sim in runs.items()
                if s_name == "sequence-gated"
            }
            if seq_runs:
                outage_runs = (cfg, seq_runs)
        if json_file.stem == "04_lossy_link":
            sensitivity_base = cfg

    matrix_df = pd.concat(matrix_frames, ignore_index=True)
    matrix_df.to_csv(out_path / "matrix_comparison.csv", index=False)
    matrix_df.to_json(out_path / "matrix_comparison.json", orient="records", indent=2)

    mean_aoi_pivot = matrix_df.pivot_table(
        index="queue_policy",
        columns="server_policy",
        values="mean_age_overall",
        aggfunc="mean",
    )
    mean_aoi_pivot.to_csv(out_path / "matrix_mean_aoi_pivot.csv")

    plot_policy_matrix_heatmap(
        matrix_df,
        out_path=str(out_path / "policy_matrix_heatmap.png"),
    )

    comparison_df = matrix_df[matrix_df["server_policy"] == "sequence-gated"].copy()
    comparison_df.to_csv(out_path / "comparison.csv", index=False)
    comparison_df.to_json(out_path / "comparison.json", orient="records", indent=2)

    plot_freshness_cost_tradeoff(
        comparison_df,
        out_path=str(out_path / "freshness_vs_cost_tradeoff.png"),
    )

    if outage_runs is not None:
        outage_cfg, runs_dict = outage_runs
        plot_aoi_timeseries(
            runs_dict,
            outage_cfg,
            out_path=str(out_path / "aoi_outage_timeseries.png"),
        )

    if sensitivity_base is not None:
        run_sensitivity_sweeps(sensitivity_base, str(out_path / "sensitivity"))
        run_hyperparameter_study(sensitivity_base, str(out_path / "hyperparameters"))

    return matrix_df


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run IoT AoI experiments and plots")
    parser.add_argument("--scenarios-dir", default="scenarios", help="Directory of scenario JSON files")
    parser.add_argument("--out-dir", default="results", help="Output directory for CSV/JSON/PNG artifacts")
    args = parser.parse_args(argv)

    df = run_all_scenarios(args.scenarios_dir, args.out_dir)
    cols = [
        "scenario",
        "queue_policy",
        "server_policy",
        "mean_age_overall",
        "p95_age_overall",
        "timely_share",
        "total_retransmissions",
        "total_traffic_sent",
        "total_energy",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
