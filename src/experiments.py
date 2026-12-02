import argparse
import copy
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
    plot_sensitivity,
)
from .reporting import generate_report, save_report
from .simulator import Simulator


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


def run_all_scenarios(
    scenarios_dir: str = "scenarios",
    out_dir: str = "results",
) -> pd.DataFrame:
    """Run all JSON scenarios across all policies, save tables, and generate plots."""
    scenarios_path = Path(scenarios_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    frames: List[pd.DataFrame] = []
    outage_runs: Optional[Tuple[SimConfig, Dict[str, Simulator]]] = None
    sensitivity_base: Optional[SimConfig] = None

    for json_file in sorted(scenarios_path.glob("*.json")):
        cfg = load_config_from_json(str(json_file))
        df, runs = run_policy_comparison(cfg, json_file.stem, out_dir=out_dir)
        frames.append(df)
        if cfg.link_outages and outage_runs is None:
            outage_runs = (cfg, runs)
        if json_file.stem == "04_lossy_link":
            sensitivity_base = cfg

    comparison_df = pd.concat(frames, ignore_index=True)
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

    return comparison_df


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run IoT AoI experiments and plots")
    parser.add_argument("--scenarios-dir", default="scenarios", help="Directory of scenario JSON files")
    parser.add_argument("--out-dir", default="results", help="Output directory for CSV/JSON/PNG artifacts")
    args = parser.parse_args(argv)

    df = run_all_scenarios(args.scenarios_dir, args.out_dir)
    cols = [
        "scenario",
        "queue_policy",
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
