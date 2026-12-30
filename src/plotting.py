from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .models import SimConfig
from .simulator import Simulator


def _aoi_sawtooth_points(
    start_time: float,
    end_time: float,
    updates: List[Dict[str, Any]],
) -> Tuple[List[float], List[float]]:
    """Build exact continuous-time sawtooth (time, age) coordinates for plotting."""
    if end_time <= start_time:
        return [], []

    times: List[float] = [start_time]
    ages: List[float] = [0.0]
    curr_t = start_time
    curr_sampling_t = start_time

    for upd in sorted(updates, key=lambda u: u["time"]):
        t = upd["time"]
        if t < curr_t or t > end_time:
            continue
        if t > curr_t:
            times.append(t)
            ages.append(t - curr_sampling_t)
        curr_t = t
        curr_sampling_t = upd["sampling_time"]
        times.append(t)
        ages.append(t - curr_sampling_t)

    if end_time > curr_t:
        times.append(end_time)
        ages.append(end_time - curr_sampling_t)

    return times, ages


def plot_aoi_timeseries(
    runs_by_policy: Dict[str, Simulator],
    config: SimConfig,
    out_path: str,
    title: str = "Age of Information Over Time (Link Outage & Recovery)",
) -> Path:
    """Plot per-node AoI sawtooth curves across policies, shading link outage windows."""
    policies = list(runs_by_policy.keys())
    fig, axes = plt.subplots(
        len(policies),
        1,
        figsize=(10, 3.2 * max(1, len(policies))),
        sharex=True,
        sharey=True,
    )
    if len(policies) == 1:
        axes = [axes]

    for ax, policy_name in zip(axes, policies):
        sim = runs_by_policy[policy_name]
        end_t = sim.now if sim.now > 0 else config.duration

        for idx, outage in enumerate(config.link_outages):
            ax.axvspan(
                outage["start"],
                outage["end"],
                color="red",
                alpha=0.14,
                label="Link Outage" if idx == 0 else None,
            )

        for node in config.nodes:
            node_updates = [
                u for u in sim.stats.aoi_updates if u["node_id"] == node.node_id
            ]
            xs, ys = _aoi_sawtooth_points(node.start_time, end_t, node_updates)
            ax.plot(xs, ys, linewidth=1.6, label=f"Node {node.node_id} (T={node.period})")

        ax.set_title(f"Policy: {policy_name}")
        ax.set_ylabel("AoI (s)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8, ncol=2)

    axes[-1].set_xlabel("Simulation Time (s)")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_freshness_cost_tradeoff(
    comparison_df: pd.DataFrame,
    out_path: str,
    title: str = "Data Freshness vs. Communication Cost Trade-off",
) -> Path:
    """Plot Mean AoI and P95 AoI against Total Energy across policies and scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    policies = comparison_df["queue_policy"].unique()
    markers = ["o", "s", "^", "D", "v"]

    for idx, policy_name in enumerate(policies):
        sub = comparison_df[comparison_df["queue_policy"] == policy_name]
        marker = markers[idx % len(markers)]
        axes[0].scatter(
            sub["total_energy"],
            sub["mean_age_overall"],
            marker=marker,
            s=70,
            alpha=0.85,
            label=policy_name,
        )
        axes[1].scatter(
            sub["total_energy"],
            sub["p95_age_overall"],
            marker=marker,
            s=70,
            alpha=0.85,
            label=policy_name,
        )
        for _, row in sub.iterrows():
            axes[0].annotate(
                row["scenario"],
                (row["total_energy"], row["mean_age_overall"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                alpha=0.75,
            )

    axes[0].set_title("Mean AoI vs. Total Energy")
    axes[0].set_xlabel("Total Energy (abstract units)")
    axes[0].set_ylabel("Mean AoI (s)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_title("P95 AoI vs. Total Energy")
    axes[1].set_xlabel("Total Energy (abstract units)")
    axes[1].set_ylabel("P95 AoI (s)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_sensitivity(
    sweep_df: pd.DataFrame,
    param_col: str,
    xlabel: str,
    out_path: str,
    title: str,
    group_col: str = "queue_policy",
) -> Path:
    """Plot Mean AoI and Total Energy sensitivity to a swept parameter."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for policy_name, sub in sweep_df.groupby(group_col):
        sub_sorted = sub.sort_values(param_col)
        axes[0].plot(
            sub_sorted[param_col],
            sub_sorted["mean_age_overall"],
            marker="o",
            linewidth=1.8,
            label=policy_name,
        )
        axes[1].plot(
            sub_sorted[param_col],
            sub_sorted["total_energy"],
            marker="s",
            linewidth=1.8,
            label=policy_name,
        )

    axes[0].set_title("Mean AoI Sensitivity")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Mean AoI (s)")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Total Energy Sensitivity")
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("Total Energy (abstract units)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_policy_matrix_heatmap(
    matrix_df: pd.DataFrame,
    out_path: str,
    title: str = "Queue x Server Policy Cross-Reference",
) -> Path:
    """Plot side-by-side heatmaps of Mean AoI and Timely Share (%) across policy pairs."""
    mean_pivot = matrix_df.pivot_table(
        index="queue_policy",
        columns="server_policy",
        values="mean_age_overall",
        aggfunc="mean",
    )
    timely_pivot = (
        matrix_df.pivot_table(
            index="queue_policy",
            columns="server_policy",
            values="timely_share",
            aggfunc="mean",
        )
        * 100.0
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    specs = [
        (axes[0], mean_pivot, "Mean AoI (s, lower is better)", "YlOrRd", "{:.2f}"),
        (axes[1], timely_pivot, "Timely Share (%, higher is better)", "YlGn", "{:.1f}%"),
    ]

    for ax, pivot, subtitle, cmap, fmt in specs:
        data = pivot.to_numpy(dtype=float)
        im = ax.imshow(data, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(list(pivot.columns), rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(list(pivot.index), fontsize=9)
        ax.set_title(subtitle)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if data.size > 0:
            vmin = float(data.min())
            vmax = float(data.max())
            mid = 0.5 * (vmin + vmax)
            for r in range(data.shape[0]):
                for c in range(data.shape[1]):
                    val = data[r, c]
                    color = "white" if val > mid and vmax > vmin else "black"
                    ax.text(
                        c,
                        r,
                        fmt.format(val),
                        ha="center",
                        va="center",
                        fontsize=9,
                        fontweight="bold",
                        color=color,
                    )

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest
