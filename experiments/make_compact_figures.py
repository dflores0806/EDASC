"""Generate the temporal and ablation figures used by the journal manuscript."""

import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/edasc-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edasc.controllers.edasc import EDASCController
from experiments.replay import load_trace
from experiments.run_baselines import run_controller
from experiments.scenarios import generate_scenario


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 140,
            "savefig.dpi": 500,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_mode_timeline(
    output_dir: Path,
    *,
    trace_path: Optional[Path] = None,
    seed: int = 0,
) -> Tuple[Path, Path]:
    """Plot EDASC's L0/L1/L2 decisions for representative S1 and S4 traces."""

    _configure_plot_style()
    source = load_trace(
        trace_path or PROJECT_ROOT / "data" / "legacy" / "vineyard_trace.csv"
    )
    scenarios = (
        ("S1", "Known threshold events"),
        ("S4", "Gradual drift"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.6), sharex=True)
    mode_value = {"L0": 0, "L1": 1, "L2": 2}

    for ax, (scenario, title) in zip(axes, scenarios):
        frame, _ = generate_scenario(source, scenario, seed)
        log = run_controller(frame, EDASCController())
        x = log["t_s"].to_numpy(dtype=float) / 60.0
        y = log["mode"].map(mode_value).to_numpy(dtype=float)
        ax.step(x, y, where="post", color="#225ea8", linewidth=1.15)

        episode_mask = frame["episode_id"].ne("NONE")
        for _, episode in frame.loc[episode_mask].groupby(
            "episode_id", sort=False
        ):
            start = float(episode["t_s"].iloc[0]) / 60.0
            end = float(episode["t_s"].iloc[-1]) / 60.0
            severity = str(episode["severity"].iloc[0])
            color = "#ef8a62" if severity == "CRITICAL" else "#fee08b"
            ax.axvspan(start, end, color=color, alpha=0.34, linewidth=0)

        drift_mask = log["drift_detected"].astype(bool)
        for drift_t in log.loc[drift_mask, "t_s"]:
            ax.axvline(
                float(drift_t) / 60.0,
                color="#7b3294",
                linewidth=1.0,
            )

        ax.set_yticks([0, 1, 2], ["L0", "L1", "L2"])
        ax.set_ylim(-0.25, 2.25)
        ax.set_title(f"{scenario}: {title}", loc="left", fontweight="bold")
        ax.grid(axis="x", color="#d9d9d9", linewidth=0.55)

    axes[-1].set_xlabel("Replay time (min)")
    fig.supylabel("Selected fidelity", x=0.015, fontsize=9)
    fig.text(
        0.99,
        0.01,
        "Shading: injected episode; purple line: confirmed drift",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0.025, 0.035, 1, 1))

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "fig_mode_timeline_compact.pdf"
    png_path = output_dir / "fig_mode_timeline_compact.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def _paired_seed_summary(
    frame: pd.DataFrame,
    metric: str,
) -> Tuple[float, float]:
    values = frame.groupby("seed", sort=True)[metric].mean()
    if values.empty:
        raise ValueError(f"No values available for metric {metric!r}")
    mean = float(values.mean())
    ci95 = (
        float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
        if len(values) > 1
        else 0.0
    )
    return mean, ci95


def make_ablation(
    ablation_runs: pd.DataFrame,
    output_dir: Path,
) -> Tuple[Path, Path]:
    """Plot communication efficiency and target fidelity for EDASC ablations."""

    _configure_plot_style()
    runs = ablation_runs.loc[ablation_runs["scenario"].ne("S0")].copy()
    variants = [
        ("rules-only", "Rules"),
        ("anomaly-only", "Anomaly"),
        ("anomaly-drift", "Anomaly\n+ drift"),
        ("edasc", "Full EDASC"),
    ]

    traffic = []
    target = []
    for key, _ in variants:
        subset = runs.loc[runs["controller"].eq(key)]
        if subset.empty:
            raise ValueError(f"Missing ablation results for {key!r}")
        traffic.append(
            _paired_seed_summary(
                subset,
                "traffic_reduction_vs_fixed_pct",
            )
        )
        target.append(
            _paired_seed_summary(
                subset,
                "episode_target_reach_rate",
            )
        )

    labels = [label for _, label in variants]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    colors = ["#9ecae1", "#6baed6", "#4292c6", "#08519c"]

    axes[0].bar(
        x,
        [value[0] for value in traffic],
        yerr=[value[1] for value in traffic],
        color=colors,
        capsize=3,
        width=0.72,
    )
    axes[0].set_ylabel("Traffic reduction vs. L2 (%)")
    axes[0].set_ylim(60, 90)
    axes[0].set_title(
        "(a) Communication efficiency",
        loc="left",
        fontweight="bold",
    )

    axes[1].bar(
        x,
        [100.0 * value[0] for value in target],
        yerr=[100.0 * value[1] for value in target],
        color=colors,
        capsize=3,
        width=0.72,
    )
    axes[1].set_ylabel("Episodes reaching target fidelity (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title(
        "(b) Required observability",
        loc="left",
        fontweight="bold",
    )

    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#d9d9d9", linewidth=0.55)
        ax.set_axisbelow(True)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "fig_ablation_compact.pdf"
    png_path = output_dir / "fig_ablation_compact.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def generate_compact_figures(
    *,
    results_dir: Path,
    output_dir: Path,
    trace_path: Optional[Path] = None,
    seed: int = 0,
) -> Sequence[Path]:
    """Generate both compact figures from frozen trace and experiment results."""

    ablation_runs = pd.read_csv(results_dir / "ablation_runs.csv")
    return (
        *make_mode_timeline(
            output_dir,
            trace_path=trace_path,
            seed=seed,
        ),
        *make_ablation(ablation_runs, output_dir),
    )

