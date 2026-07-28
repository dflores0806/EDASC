"""Run the separate timing and memory-overhead benchmark."""

import argparse
from pathlib import Path

from experiments.metrics import aggregate_metrics
from experiments.replay import load_trace
from experiments.run_experiments import MAIN_CONTROLLERS, run_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure EDASC software timing and traced Python heap."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/legacy/vineyard_trace.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/edasc"),
    )
    parser.add_argument("--repetitions", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_trace(args.input)
    runs = run_matrix(
        source,
        controllers=MAIN_CONTROLLERS,
        scenarios=("S2",),
        seeds=tuple(range(args.repetitions)),
        period_s=5.0,
        profile_memory=True,
        suite="overhead",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "overhead_runs.csv", index=False)
    aggregate_metrics(
        runs,
        group_columns=("controller",),
    ).to_csv(args.output_dir / "overhead_summary.csv", index=False)
    print(f"Overhead repetitions: {args.repetitions}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
