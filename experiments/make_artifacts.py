"""Create paper-ready tables, figures, and paired comparisons."""

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/edasc-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.metrics import aggregate_metrics
from experiments.make_compact_figures import generate_compact_figures


CONTROLLER_LABELS = {
    "fixed-l2": "Fixed L2",
    "periodic": "Periodic-5",
    "rule-based": "Rule-based",
    "adaptive": "Adaptive",
    "edasc": "EDASC",
    "rules-only": "Rules only",
    "anomaly-only": "Anomaly only",
    "anomaly-drift": "Anomaly + drift",
}

CONTROLLER_ORDER = {
    name: index
    for index, name in enumerate(
        (
            "fixed-l2",
            "periodic",
            "rule-based",
            "adaptive",
            "edasc",
            "rules-only",
            "anomaly-only",
            "anomaly-drift",
        )
    )
}


def _fmt_mean_ci(mean: Any, ci95: Any, *, scale: float = 1.0) -> str:
    if pd.isna(mean):
        return "--"
    mean_value = float(mean) * scale
    ci_value = 0.0 if pd.isna(ci95) else float(ci95) * scale
    return f"{mean_value:.2f} $\\pm$ {ci_value:.2f}"


def _mean_ci(
    frame: pd.DataFrame,
    metric: str,
    *,
    paired_by_seed: bool = False,
) -> Tuple[Optional[float], Optional[float]]:
    numeric = pd.to_numeric(frame[metric], errors="coerce")
    if paired_by_seed and "seed" in frame.columns:
        values = (
            frame.assign(_metric=numeric)
            .groupby("seed", sort=True)["_metric"]
            .mean()
            .dropna()
        )
    else:
        values = numeric.dropna()
    if values.empty:
        return None, None
    mean = float(values.mean())
    if len(values) == 1:
        return mean, 0.0
    ci95 = float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, ci95


def _write_latex(frame: pd.DataFrame, path: Path, *, caption: str, label: str) -> None:
    column_format = "l" + "r" * (len(frame.columns) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{column_format}}}",
        "\\toprule",
        " & ".join(str(column) for column in frame.columns) + " \\\\",
        "\\midrule",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(str(value) for value in row) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_main_table(
    runs: pd.DataFrame,
    output_dir: Path,
    *,
    overhead_runs: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    event_runs = runs.loc[runs["scenario"].ne("S0")]
    rows: List[Dict[str, str]] = []
    for controller in (
        "fixed-l2",
        "periodic",
        "rule-based",
        "adaptive",
        "edasc",
    ):
        all_controller = runs.loc[runs["controller"].eq(controller)]
        event_controller = event_runs.loc[event_runs["controller"].eq(controller)]
        row: Dict[str, str] = {
            "Strategy": CONTROLLER_LABELS[controller],
        }
        for label, metric, scale in (
            ("Traffic reduction (\\%)", "traffic_reduction_vs_fixed_pct", 1.0),
            ("Event coverage (\\%)", "event_sample_coverage", 100.0),
            ("Episode target (\\%)", "episode_target_reach_rate", 100.0),
            ("F1 (\\%)", "f1", 100.0),
        ):
            source = event_controller
            mean, ci = _mean_ci(source, metric, paired_by_seed=True)
            row[label] = _fmt_mean_ci(mean, ci, scale=scale)
        mean, ci = _mean_ci(
            all_controller,
            "processing_time_p95_us",
            paired_by_seed=True,
        )
        row["Processing p95 ($\\mu$s)"] = _fmt_mean_ci(mean, ci)
        peak_source = (
            overhead_runs.loc[overhead_runs["controller"].eq(controller)]
            if overhead_runs is not None
            else all_controller
        )
        peak = pd.to_numeric(
            peak_source["peak_memory_bytes"],
            errors="coerce",
        ) / (1024.0 * 1024.0)
        if peak.notna().any():
            mean = float(peak.mean())
            ci = (
                float(1.96 * peak.std(ddof=1) / np.sqrt(peak.count()))
                if peak.count() > 1
                else 0.0
            )
            row["Peak heap (MiB)"] = _fmt_mean_ci(mean, ci)
        else:
            row["Peak heap (MiB)"] = "--"
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "table_main.csv", index=False)
    _write_latex(
        table,
        output_dir / "table_main.tex",
        caption=(
            "Main comparison across event scenarios. Values are means and "
            "95\\% confidence intervals across paired seeds."
        ),
        label="tab:main_comparison",
    )
    return table


def build_detection_table(runs: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    detection = runs.loc[
        runs["controller"].isin(("rule-based", "adaptive", "edasc"))
        & runs["scenario"].ne("S0")
    ]
    summary = aggregate_metrics(
        detection,
        group_columns=("controller", "scenario"),
    )
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            {
                "Strategy": CONTROLLER_LABELS[row["controller"]],
                "Scenario": row["scenario"],
                "Precision (\\%)": _fmt_mean_ci(
                    row.get("precision_mean"),
                    row.get("precision_ci95"),
                    scale=100.0,
                ),
                "Recall (\\%)": _fmt_mean_ci(
                    row.get("recall_mean"),
                    row.get("recall_ci95"),
                    scale=100.0,
                ),
                "F1 (\\%)": _fmt_mean_ci(
                    row.get("f1_mean"),
                    row.get("f1_ci95"),
                    scale=100.0,
                ),
                "Episodes (\\%)": _fmt_mean_ci(
                    row.get("episode_detection_rate_mean"),
                    row.get("episode_detection_rate_ci95"),
                    scale=100.0,
                ),
                "Delay p95 (s)": _fmt_mean_ci(
                    row.get("alert_delay_p95_s_mean"),
                    row.get("alert_delay_p95_s_ci95"),
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "table_detection_by_scenario.csv", index=False)
    _write_latex(
        table,
        output_dir / "table_detection_by_scenario.tex",
        caption="Detection quality by injected scenario.",
        label="tab:detection_scenarios",
    )
    return table


def build_ablation_table(runs: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    event_runs = runs.loc[runs["scenario"].ne("S0")]
    rows = []
    for controller in (
        "rules-only",
        "anomaly-only",
        "anomaly-drift",
        "edasc",
    ):
        subset = event_runs.loc[event_runs["controller"].eq(controller)]
        row = {"Variant": CONTROLLER_LABELS[controller]}
        for label, metric, scale in (
            ("Traffic reduction (\\%)", "traffic_reduction_vs_fixed_pct", 1.0),
            ("Recall (\\%)", "recall", 100.0),
            ("F1 (\\%)", "f1", 100.0),
            ("Episodes (\\%)", "episode_detection_rate", 100.0),
            ("Target reached (\\%)", "episode_target_reach_rate", 100.0),
        ):
            mean, ci = _mean_ci(subset, metric, paired_by_seed=True)
            row[label] = _fmt_mean_ci(mean, ci, scale=scale)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "table_ablation.csv", index=False)
    _write_latex(
        table,
        output_dir / "table_ablation.tex",
        caption="One-component-at-a-time ablation results.",
        label="tab:ablation",
    )
    return table


def _paired_bootstrap(
    values: np.ndarray,
    *,
    iterations: int = 5000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    if values.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, values.size), replace=True)
    means = samples.mean(axis=1)
    return (
        float(values.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def build_paired_comparisons(runs: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    target = runs.loc[runs["controller"].eq("edasc")]
    for reference in ("rule-based", "adaptive"):
        baseline = runs.loc[runs["controller"].eq(reference)]
        for metric, better in (
            ("traffic_reduction_vs_fixed_pct", "higher"),
            ("event_sample_coverage", "higher"),
            ("episode_detection_rate", "higher"),
            ("f1", "higher"),
            ("processing_time_p95_us", "lower"),
        ):
            paired = target[["scenario", "seed", metric]].merge(
                baseline[["scenario", "seed", metric]],
                on=["scenario", "seed"],
                suffixes=("_target", "_reference"),
            ).dropna()
            paired["delta"] = (
                paired[f"{metric}_target"]
                - paired[f"{metric}_reference"]
            )
            deltas = (
                paired.groupby("seed", sort=True)["delta"]
                .mean()
                .to_numpy(dtype=float)
            )
            mean, low, high = _paired_bootstrap(deltas)
            rows.append(
                {
                    "target": "edasc",
                    "reference": reference,
                    "metric": metric,
                    "better": better,
                    "paired_runs": int(len(deltas)),
                    "mean_paired_delta": mean,
                    "bootstrap_ci95_low": low,
                    "bootstrap_ci95_high": high,
                }
            )
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    return comparisons


def plot_tradeoff(runs: pd.DataFrame, output_dir: Path) -> None:
    event_runs = runs.loc[runs["scenario"].ne("S0")]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for controller in (
        "fixed-l2",
        "periodic",
        "rule-based",
        "adaptive",
        "edasc",
    ):
        subset = event_runs.loc[event_runs["controller"].eq(controller)]
        x, x_ci = _mean_ci(
            subset,
            "traffic_reduction_vs_fixed_pct",
            paired_by_seed=True,
        )
        y, y_ci = _mean_ci(
            subset,
            "event_sample_coverage",
            paired_by_seed=True,
        )
        if x is None or y is None:
            continue
        ax.errorbar(
            x,
            100.0 * y,
            xerr=x_ci,
            yerr=100.0 * (y_ci or 0.0),
            marker="o",
            capsize=3,
            linestyle="none",
            label=CONTROLLER_LABELS[controller],
        )
    ax.set_xlabel("Traffic reduction vs. Fixed L2 (%)")
    ax.set_ylabel("High-fidelity event-sample coverage (%)")
    ax.set_xlim(left=-3)
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_tradeoff.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "fig_tradeoff.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_detection_by_scenario(runs: pd.DataFrame, output_dir: Path) -> None:
    scenarios = ["S1", "S2", "S3", "S4"]
    controllers = ["rule-based", "adaptive", "edasc"]
    hatches = ("///", "\\\\\\", "...")
    x = np.arange(len(scenarios))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for offset, controller in enumerate(controllers):
        means = []
        errors = []
        for scenario in scenarios:
            subset = runs.loc[
                runs["controller"].eq(controller)
                & runs["scenario"].eq(scenario)
            ]
            mean, ci = _mean_ci(subset, "episode_detection_rate")
            means.append(100.0 * (mean or 0.0))
            errors.append(100.0 * (ci or 0.0))
        bars = ax.bar(
            x + (offset - 1) * width,
            means,
            width,
            yerr=errors,
            capsize=2,
            label=CONTROLLER_LABELS[controller],
            hatch=hatches[offset],
            edgecolor="black",
            linewidth=0.6,
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.0f}" for value in means],
            padding=3,
            fontsize=8,
        )
    ax.set_xticks(x, scenarios)
    ax.set_ylabel("Detected episodes (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_episode_detection.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "fig_episode_detection.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_scalability(runs: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for controller in ("rule-based", "edasc"):
        subset = runs.loc[runs["controller"].eq(controller)]
        grouped = subset.groupby("stream_count", sort=True)
        counts = []
        throughput = []
        throughput_ci = []
        memory = []
        memory_ci = []
        for count, group in grouped:
            counts.append(int(count))
            mean, ci = _mean_ci(group, "throughput_samples_s")
            throughput.append(mean)
            throughput_ci.append(ci)
            memory_values = (
                pd.to_numeric(group["peak_memory_bytes"], errors="coerce")
                / (1024.0 * 1024.0)
            )
            memory.append(float(memory_values.mean()))
            memory_ci.append(
                float(
                    1.96
                    * memory_values.std(ddof=1)
                    / np.sqrt(memory_values.count())
                )
                if memory_values.count() > 1
                else 0.0
            )
        axes[0].errorbar(
            counts,
            throughput,
            yerr=throughput_ci,
            marker="o",
            capsize=3,
            label=CONTROLLER_LABELS[controller],
        )
        axes[1].errorbar(
            counts,
            memory,
            yerr=memory_ci,
            marker="o",
            capsize=3,
            label=CONTROLLER_LABELS[controller],
        )
    axes[0].set_ylabel("Throughput (samples/s)")
    axes[1].set_ylabel("Peak traced heap (MiB)")
    for axis in axes:
        axis.set_xlabel("Number of simulated streams")
        axis.set_xscale("log")
        axis.set_xticks([1, 10, 50, 100], ["1", "10", "50", "100"])
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_scalability.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "fig_scalability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_scalability_table(runs: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    summary = aggregate_metrics(
        runs,
        group_columns=("controller", "stream_count"),
    )
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            {
                "Strategy": CONTROLLER_LABELS[row["controller"]],
                "Streams": int(row["stream_count"]),
                "Throughput (samples/s)": _fmt_mean_ci(
                    row.get("throughput_samples_s_mean"),
                    row.get("throughput_samples_s_ci95"),
                ),
                "Time/sample ($\\mu$s)": _fmt_mean_ci(
                    row.get("processing_time_per_sample_us_mean"),
                    row.get("processing_time_per_sample_us_ci95"),
                ),
                "Peak heap (MiB)": _fmt_mean_ci(
                    (
                        row.get("peak_memory_bytes_mean")
                        / (1024.0 * 1024.0)
                        if pd.notna(row.get("peak_memory_bytes_mean"))
                        else np.nan
                    ),
                    (
                        row.get("peak_memory_bytes_ci95")
                        / (1024.0 * 1024.0)
                        if pd.notna(row.get("peak_memory_bytes_ci95"))
                        else np.nan
                    ),
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "table_scalability.csv", index=False)
    _write_latex(
        table,
        output_dir / "table_scalability.tex",
        caption="Sequential interleaved multi-stream scalability.",
        label="tab:scalability",
    )
    return table


def build_sensitivity_table(
    runs: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    rows = []
    setting_order = [
        "default",
        "reference_window_60",
        "reference_window_240",
        "warning_score_1.6",
        "warning_score_2.2",
        "warning_persistence_3",
        "warning_persistence_7",
        "cooldown_s_15",
        "cooldown_s_60",
    ]
    for setting_id in setting_order:
        subset = runs.loc[runs["setting_id"].eq(setting_id)]
        if subset.empty:
            continue
        parameter = str(subset.iloc[0]["parameter"])
        value = subset.iloc[0]["parameter_value"]
        row = {
            "Setting": "Default" if setting_id == "default" else parameter,
            "Value": "--" if setting_id == "default" else f"{float(value):g}",
        }
        for label, metric, scale in (
            ("Traffic reduction (\\%)", "traffic_reduction_vs_fixed_pct", 1.0),
            ("F1 (\\%)", "f1", 100.0),
            ("Episodes (\\%)", "episode_detection_rate", 100.0),
            ("Target reached (\\%)", "episode_target_reach_rate", 100.0),
        ):
            mean, ci = _mean_ci(subset, metric, paired_by_seed=True)
            row[label] = _fmt_mean_ci(mean, ci, scale=scale)
        mean, ci = _mean_ci(
            subset,
            "false_alert_starts",
            paired_by_seed=True,
        )
        row["False-alert starts"] = _fmt_mean_ci(mean, ci)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "table_sensitivity.csv", index=False)
    _write_latex(
        table,
        output_dir / "table_sensitivity.tex",
        caption="One-factor-at-a-time EDASC sensitivity analysis.",
        label="tab:sensitivity",
    )
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate EDASC paper tables and figures."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/edasc"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/edasc/artifacts"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    main_runs = pd.read_csv(args.results_dir / "main_runs.csv")
    ablation_runs = pd.read_csv(args.results_dir / "ablation_runs.csv")
    scalability_runs = pd.read_csv(args.results_dir / "scalability_runs.csv")
    overhead_path = args.results_dir / "overhead_runs.csv"
    overhead_runs = (
        pd.read_csv(overhead_path) if overhead_path.exists() else None
    )

    build_main_table(
        main_runs,
        args.output_dir,
        overhead_runs=overhead_runs,
    )
    build_detection_table(main_runs, args.output_dir)
    build_ablation_table(ablation_runs, args.output_dir)
    build_paired_comparisons(main_runs, args.output_dir)
    build_scalability_table(scalability_runs, args.output_dir)
    plot_tradeoff(main_runs, args.output_dir)
    plot_detection_by_scenario(main_runs, args.output_dir)
    plot_scalability(scalability_runs, args.output_dir)
    generate_compact_figures(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
    )

    sensitivity_path = args.results_dir / "sensitivity_runs.csv"
    if sensitivity_path.exists():
        sensitivity = pd.read_csv(sensitivity_path)
        build_sensitivity_table(sensitivity, args.output_dir)
    print(f"Tables and five experimental figures: {args.output_dir}")


if __name__ == "__main__":
    main()
