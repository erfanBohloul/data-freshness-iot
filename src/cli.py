import argparse
import cmd
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .interfaces import QueuePolicy, ServerPolicy
from .models import NodeConfig, SimConfig
from .policies import (
    FIFOPolicy,
    MaxAgeReductionPolicy,
    MaxAgeThresholdServerPolicy,
    MinUpdateIntervalServerPolicy,
    ReplaceOlderPolicy,
    SequenceGatedServerPolicy,
    TimestampGatedServerPolicy,
)
from .reporting import format_report, generate_report, save_report
from .simulator import Simulator

QUEUE_POLICIES: Dict[str, Callable[[], QueuePolicy]] = {
    "fifo": FIFOPolicy,
    "replace-older": ReplaceOlderPolicy,
    "max-age-reduction": MaxAgeReductionPolicy,
}

SERVER_POLICIES: Dict[str, Callable[[], ServerPolicy]] = {
    "sequence-gated": SequenceGatedServerPolicy,
    "timestamp-gated": TimestampGatedServerPolicy,
    "max-age-threshold": MaxAgeThresholdServerPolicy,
    "min-update-interval": MinUpdateIntervalServerPolicy,
}


def load_config_from_json(path: str) -> SimConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = [
        NodeConfig(
            node_id=n["node_id"],
            period=n["period"],
            start_time=n.get("start_time", 0.0),
            message_size=n.get("message_size", 1.0),
        )
        for n in data["nodes"]
    ]
    return SimConfig(
        duration=data["duration"],
        nodes=nodes,
        local_delay=data.get("local_delay", 0.0),
        link_capacity=data.get("link_capacity", 1.0),
        queue_size=data.get("queue_size"),
        error_rate=data.get("error_rate", 0.0),
        ack_error_rate=data.get("ack_error_rate", 0.0),
        ack_delay=data.get("ack_delay", 0.0),
        retx_timeout=data.get("retx_timeout", 2.0),
        max_retransmissions=data.get("max_retransmissions", 3),
        energy_per_tx=data.get("energy_per_tx", 1.0),
        seed=data.get("seed", 42),
        link_outages=data.get("link_outages", []),
    )


def print_summary(sim: Simulator) -> None:
    s = sim.stats
    print("\n=== Simulation Summary ===")
    print(f"Clock:            {sim.now:.3f} / {sim.config.duration:.3f}")
    print(f"Link up:          {sim.link_up}")
    print(f"Generated:        {s.total_generated}")
    print(f"Transmissions:    {s.total_transmissions} (retx: {s.total_retransmissions})")
    print(f"ACKs received:    {s.total_acks}")
    print(f"Server duplicates:{s.total_duplicates_at_server}")
    print(f"Dropped (queue):  {s.total_dropped_queue}")
    print(f"Expired (retx):   {s.total_expired_retx}")
    print(f"Total energy:     {s.total_energy:.2f}")
    print(f"Server state:     {sim.server_policy.latest_sampling_times()}")


class InteractiveShell(cmd.Cmd):
    intro = "Interactive IoT Simulator. Type 'help' or '?' for commands."
    prompt = "(sim) "

    def __init__(self, sim: Simulator) -> None:
        super().__init__()
        self.sim = sim
        self.sim.initialize()

    def do_step(self, arg: str) -> None:
        """Step forward by N events (default 1): step [n]"""
        n = int(arg.strip()) if arg.strip() else 1
        for _ in range(n):
            ev = self.sim.step()
            if ev is None:
                print("No more events.")
                break
            print(f"[t={ev.time:.3f}] {ev.event_type.name} {ev.payload}")

    def do_advance(self, arg: str) -> None:
        """Advance simulation by dt seconds: advance <dt>"""
        if not arg.strip():
            print("Usage: advance <dt>")
            return
        dt = float(arg.strip())
        before = len(self.sim.stats.trace)
        self.sim.run_until(self.sim.now + dt)
        for entry in self.sim.stats.trace[before:]:
            print(entry)
        print(f"Clock is now {self.sim.now:.3f}")

    def do_continue(self, arg: str) -> bool:
        """Run remaining events to completion and exit."""
        self.sim.run()
        print_summary(self.sim)
        return True

    def do_status(self, arg: str) -> None:
        """Show current global state, queue, in-flight packet, and server state."""
        q_items = [m.key for m in self.sim.queue]
        in_flight = self.sim.in_flight.key if self.sim.in_flight else None
        print(
            f"t={self.sim.now:.3f} | link_up={self.sim.link_up} | "
            f"error_rate={self.sim.config.error_rate} | "
            f"ack_error_rate={self.sim.config.ack_error_rate} | "
            f"capacity={self.sim.config.link_capacity}"
        )
        print(f"in_flight={in_flight} | queue={q_items}")
        print(f"server_latest_sampling={self.sim.server_policy.latest_sampling_times()}")

    def do_link(self, arg: str) -> None:
        """Change link state online: link <up|down>"""
        val = arg.strip().lower()
        if val == "up":
            self.sim.set_link_up(True)
            print("Link set UP.")
        elif val == "down":
            self.sim.set_link_up(False)
            print("Link set DOWN.")
        else:
            print("Usage: link <up|down>")

    def do_set(self, arg: str) -> None:
        """Change global link parameters online: set <error_rate|ack_error_rate|capacity> <value>"""
        parts = arg.strip().split()
        if len(parts) != 2:
            print("Usage: set <error_rate|ack_error_rate|capacity> <value>")
            return
        key, raw_val = parts
        val = float(raw_val)
        if key == "error_rate":
            self.sim.config.error_rate = val
        elif key == "ack_error_rate":
            self.sim.config.ack_error_rate = val
        elif key == "capacity":
            self.sim.config.link_capacity = val
        else:
            print(f"Unknown parameter: {key}")
            return
        print(f"Updated {key} = {val}")

    def do_trace(self, arg: str) -> None:
        """Show last K trace entries (default 10): trace [k]"""
        k = int(arg.strip()) if arg.strip() else 10
        for entry in self.sim.stats.trace[-k:]:
            print(entry)

    def do_quit(self, arg: str) -> bool:
        """Exit interactive mode."""
        print_summary(self.sim)
        return True

    do_EOF = do_quit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IoT Data Freshness Simulator CLI")
    parser.add_argument("--config", type=str, help="Path to JSON scenario file")
    parser.add_argument(
        "--queue-policy",
        choices=list(QUEUE_POLICIES.keys()),
        default="fifo",
        help="Gateway queue policy",
    )
    parser.add_argument(
        "--server-policy",
        choices=list(SERVER_POLICIES.keys()),
        default="sequence-gated",
        help="Server acceptance policy",
    )
    parser.add_argument("--duration", type=float, default=10.0, help="Simulation duration (if no --config)")
    parser.add_argument("--capacity", type=float, default=2.0, help="Link capacity (if no --config)")
    parser.add_argument("--error-rate", type=float, default=0.0, help="Data packet error rate")
    parser.add_argument("--ack-error-rate", type=float, default=0.0, help="ACK packet error rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--trace", action="store_true", help="Print full event trace after run")
    parser.add_argument("--out-dir", type=str, help="Save report.json, report.txt, and trace.csv to directory")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run and compare all registered queue policies on the same scenario",
    )
    parser.add_argument(
        "--compare-matrix",
        action="store_true",
        help="Cross-reference all registered queue and server policy pairs on the same scenario",
    )
    parser.add_argument("-i", "--interactive", action="store_true", help="Run in interactive step-by-step mode")
    return parser


def _run_compare(
    config: SimConfig,
    server_policy_name: str,
    out_dir: Optional[str],
) -> None:
    """Run all registered queue policies on the same SimConfig and print a comparison table."""
    reports = []
    for q_name, q_factory in QUEUE_POLICIES.items():
        sim = Simulator(config, q_factory(), SERVER_POLICIES[server_policy_name]())
        sim.run()
        report = generate_report(sim, q_name, server_policy_name)
        reports.append(report)
        if out_dir:
            save_report(report, sim.stats.trace, str(Path(out_dir) / q_name))

    print("\n=== Policy Comparison ===")
    header = (
        f"{'Policy':<18} | {'MeanAoI':>8} | {'P95AoI':>8} | {'Timely%':>7} | "
        f"{'Tx':>4} | {'Retx':>4} | {'DropQ':>5} | {'Exp':>3} | {'Traffic':>8} | {'Energy':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.queue_policy:<18} | {r.mean_age_overall:>8.4f} | {r.p95_age_overall:>8.4f} | "
            f"{r.timely_share * 100:>6.1f}% | {r.total_transmissions:>4} | "
            f"{r.total_retransmissions:>4} | {r.total_dropped_queue:>5} | "
            f"{r.total_expired_retx:>3} | {r.total_traffic_sent:>8.2f} | {r.total_energy:>8.2f}"
        )


def _run_compare_matrix(
    config: SimConfig,
    scenario_name: str,
    out_dir: Optional[str],
) -> None:
    """Run the full QueuePolicy x ServerPolicy matrix and print summary and pivot tables."""
    from .experiments import run_policy_matrix

    matrix_df, _ = run_policy_matrix(
        config,
        scenario_name=scenario_name,
        out_dir=out_dir,
    )

    print("\n=== Queue x Server Policy Matrix ===")
    cols = [
        "queue_policy",
        "server_policy",
        "mean_age_overall",
        "p95_age_overall",
        "timely_share",
        "total_accepted",
        "total_duplicates_at_server",
        "total_energy",
    ]
    print(matrix_df[cols].to_string(index=False))

    pivot = matrix_df.pivot(
        index="queue_policy",
        columns="server_policy",
        values="mean_age_overall",
    )
    print("\n=== Mean AoI Cross-Reference Pivot ===")
    print(pivot.to_string(float_format=lambda v: f"{v:.4f}"))


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config:
        config = load_config_from_json(str(Path(args.config)))
    else:
        config = SimConfig(
            duration=args.duration,
            nodes=[
                NodeConfig(node_id=1, period=2.0, start_time=0.0),
                NodeConfig(node_id=2, period=3.0, start_time=0.5),
            ],
            link_capacity=args.capacity,
            error_rate=args.error_rate,
            ack_error_rate=args.ack_error_rate,
            seed=args.seed,
        )

    if args.interactive:
        queue_policy = QUEUE_POLICIES[args.queue_policy]()
        server_policy = SERVER_POLICIES[args.server_policy]()
        sim = Simulator(config, queue_policy, server_policy)
        InteractiveShell(sim).cmdloop()
        return

    if args.compare:
        _run_compare(config, args.server_policy, args.out_dir)
        return

    if args.compare_matrix:
        scenario_name = Path(args.config).stem if args.config else "default"
        _run_compare_matrix(config, scenario_name, args.out_dir)
        return

    queue_policy = QUEUE_POLICIES[args.queue_policy]()
    server_policy = SERVER_POLICIES[args.server_policy]()
    sim = Simulator(config, queue_policy, server_policy)

    sim.run()
    report = generate_report(sim, args.queue_policy, args.server_policy)
    print()
    print(format_report(report))
    if args.out_dir:
        paths = save_report(report, sim.stats.trace, args.out_dir)
        print(f"\nSaved report & trace to: {Path(args.out_dir).resolve()}")
        for k, p in paths.items():
            print(f"  - {k}: {p}")
    if args.trace:
        print("\n=== Event Trace ===")
        for entry in sim.stats.trace:
            print(entry)


if __name__ == "__main__":
    main()
