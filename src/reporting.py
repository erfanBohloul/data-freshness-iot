import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .simulator import Simulator


@dataclass
class NodeReport:
    node_id: int
    generated: int
    accepted: int
    timely_accepted: int
    timely_share: float
    duplicates: int
    dropped_queue: int
    expired_retx: int
    transmissions: int
    retransmissions: int
    mean_age: float
    p95_age: float


@dataclass
class SimulationReport:
    queue_policy: str
    server_policy: str
    duration: float
    clock: float
    seed: int
    total_generated: int
    total_accepted: int
    timely_share: float
    total_transmissions: int
    total_retransmissions: int
    total_acks: int
    total_duplicates_at_server: int
    total_dropped_queue: int
    total_expired_retx: int
    total_traffic_sent: float
    total_energy: float
    mean_age_overall: float
    p95_age_overall: float
    nodes: List[NodeReport]


def _build_age_intervals(
    start_time: float,
    end_time: float,
    updates: List[Dict[str, Any]],
) -> List[Tuple[float, float, float]]:
    """Build (age_start, age_end, duration) segments for a single node."""
    if end_time <= start_time:
        return []

    intervals: List[Tuple[float, float, float]] = []
    curr_t = start_time
    curr_sampling_t = start_time

    for upd in sorted(updates, key=lambda u: u["time"]):
        t = upd["time"]
        if t < curr_t or t > end_time:
            continue
        if t > curr_t:
            a0 = curr_t - curr_sampling_t
            a1 = t - curr_sampling_t
            intervals.append((a0, a1, t - curr_t))
        curr_t = t
        curr_sampling_t = upd["sampling_time"]

    if end_time > curr_t:
        a0 = curr_t - curr_sampling_t
        a1 = end_time - curr_sampling_t
        intervals.append((a0, a1, end_time - curr_t))

    return intervals


def compute_mean_and_p95_age(
    start_time: float,
    end_time: float,
    updates: List[Dict[str, Any]],
) -> Tuple[float, float]:
    """Compute exact time-averaged mean AoI and time-weighted 95th percentile AoI."""
    intervals = _build_age_intervals(start_time, end_time, updates)
    if not intervals:
        return 0.0, 0.0

    total_time = sum(d for _, _, d in intervals)
    if total_time <= 0.0:
        return 0.0, 0.0

    area = sum(0.5 * (a0 + a1) * d for a0, a1, d in intervals)
    mean_age = area / total_time

    lo = min(a0 for a0, _, _ in intervals)
    hi = max(a1 for _, a1, _ in intervals)
    target = 0.95 * total_time

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        covered = 0.0
        for a0, a1, d in intervals:
            if mid >= a1:
                covered += d
            elif mid > a0:
                covered += min(d, mid - a0)
        if covered < target:
            lo = mid
        else:
            hi = mid

    return mean_age, 0.5 * (lo + hi)


def generate_report(
    sim: Simulator,
    queue_policy_name: str = "unknown",
    server_policy_name: str = "unknown",
    timely_threshold_factor: float = 1.0,
) -> SimulationReport:
    """Gather data from all simulator components and build a structured report."""
    end_t = sim.now if sim.now > 0 else sim.config.duration
    trace = sim.stats.trace

    node_reports: List[NodeReport] = []
    total_accepted = 0
    total_timely = 0

    for node in sim.config.nodes:
        nid = node.node_id
        node_updates = [u for u in sim.stats.aoi_updates if u["node_id"] == nid]
        mean_age, p95_age = compute_mean_and_p95_age(node.start_time, end_t, node_updates)

        threshold = node.period * timely_threshold_factor
        timely_cnt = sum(1 for u in node_updates if u["age_at_arrival"] <= threshold)
        accepted_cnt = len(node_updates)
        total_accepted += accepted_cnt
        total_timely += timely_cnt

        generated = sum(
            1 for e in trace if e["event"] == "SAMPLE" and e.get("node_id") == nid
        )
        duplicates = sum(
            1
            for e in trace
            if e["event"] == "SERVER_DUPLICATE" and e.get("node_id") == nid
        )
        dropped_q = sum(
            1 for e in trace if e["event"] == "QUEUE_DROP" and e.get("node_id") == nid
        )
        expired_r = sum(
            1 for e in trace if e["event"] == "MSG_EXPIRED" and e.get("node_id") == nid
        )
        tx_cnt = sum(
            1 for e in trace if e["event"] == "TX_START" and e.get("node_id") == nid
        )
        retx_cnt = sum(
            1
            for e in trace
            if e["event"] == "TX_START"
            and e.get("node_id") == nid
            and e.get("attempt", 1) > 1
        )

        node_reports.append(
            NodeReport(
                node_id=nid,
                generated=generated,
                accepted=accepted_cnt,
                timely_accepted=timely_cnt,
                timely_share=(timely_cnt / accepted_cnt) if accepted_cnt else 0.0,
                duplicates=duplicates,
                dropped_queue=dropped_q,
                expired_retx=expired_r,
                transmissions=tx_cnt,
                retransmissions=retx_cnt,
                mean_age=mean_age,
                p95_age=p95_age,
            )
        )

    mean_overall = (
        sum(n.mean_age for n in node_reports) / len(node_reports)
        if node_reports
        else 0.0
    )
    p95_overall = (
        sum(n.p95_age for n in node_reports) / len(node_reports)
        if node_reports
        else 0.0
    )

    return SimulationReport(
        queue_policy=queue_policy_name,
        server_policy=server_policy_name,
        duration=sim.config.duration,
        clock=sim.now,
        seed=sim.config.seed,
        total_generated=sim.stats.total_generated,
        total_accepted=total_accepted,
        timely_share=(total_timely / total_accepted) if total_accepted else 0.0,
        total_transmissions=sim.stats.total_transmissions,
        total_retransmissions=sim.stats.total_retransmissions,
        total_acks=sim.stats.total_acks,
        total_duplicates_at_server=sim.stats.total_duplicates_at_server,
        total_dropped_queue=sim.stats.total_dropped_queue,
        total_expired_retx=sim.stats.total_expired_retx,
        total_traffic_sent=sim.stats.total_traffic_sent,
        total_energy=sim.stats.total_energy,
        mean_age_overall=mean_overall,
        p95_age_overall=p95_overall,
        nodes=node_reports,
    )


def format_report(report: SimulationReport) -> str:
    lines = [
        "=== Simulation Report ===",
        f"Queue Policy:     {report.queue_policy}",
        f"Server Policy:    {report.server_policy}",
        f"Clock / Duration: {report.clock:.3f} / {report.duration:.3f} (seed={report.seed})",
        f"Generated / Acc:  {report.total_generated} / {report.total_accepted}",
        f"Timely Share:     {report.timely_share * 100:.1f}%",
        f"Mean AoI (avg):   {report.mean_age_overall:.4f}",
        f"P95 AoI (avg):    {report.p95_age_overall:.4f}",
        f"Transmissions:    {report.total_transmissions} (retx: {report.total_retransmissions})",
        f"ACKs / Dups:      {report.total_acks} / {report.total_duplicates_at_server}",
        f"Drops (Q / Exp):  {report.total_dropped_queue} / {report.total_expired_retx}",
        f"Traffic Sent:     {report.total_traffic_sent:.2f}",
        f"Total Energy:     {report.total_energy:.2f}",
        "",
        "Per-Node Breakdown:",
        "  Node | Gen | Acc | Timely% | MeanAoI | P95AoI  | Tx (Retx) | Dup | DropQ | Exp",
    ]
    for n in report.nodes:
        lines.append(
            f"  {n.node_id:>4} | {n.generated:>3} | {n.accepted:>3} | "
            f"{n.timely_share * 100:>6.1f}% | {n.mean_age:>7.4f} | {n.p95_age:>7.4f} | "
            f"{n.transmissions:>2} ({n.retransmissions:>4}) | {n.duplicates:>3} | "
            f"{n.dropped_queue:>5} | {n.expired_retx:>3}"
        )
    return "\n".join(lines)


def save_report(
    report: SimulationReport,
    trace: List[Dict[str, Any]],
    out_dir: str,
) -> Dict[str, Path]:
    """Save report JSON, formatted text report, and event trace CSV to out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "report.json"
    txt_path = out_path / "report.txt"
    csv_path = out_path / "trace.csv"

    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    txt_path.write_text(format_report(report) + "\n", encoding="utf-8")
    pd.DataFrame(trace).to_csv(csv_path, index=False)

    return {"json": json_path, "txt": txt_path, "csv": csv_path}
