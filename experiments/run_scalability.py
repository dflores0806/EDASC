"""Measure sequential multi-stream scalability for rule-based control and EDASC."""

import argparse
import json
import tracemalloc
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Sequence

import pandas as pd

from edasc.payload import build_transmission
from edasc.state import EDASCState
from experiments.metrics import aggregate_metrics
from experiments.replay import load_trace
from experiments.run_experiments import build_experiment_controller
from experiments.scenarios import SCENARIOS, generate_scenario


def run_scalability_trial(
    source: pd.DataFrame,
    *,
    controller_name: str,
    stream_count: int,
    repetition: int,
    memory_samples: int = 600,
) -> Dict[str, Any]:
    """Replay interleaved independent streams without retaining per-sample logs."""

    if stream_count < 1:
        raise ValueError("stream_count must be at least one")

    scenario_names = tuple(SCENARIOS)
    records: List[List[Dict[str, Any]]] = []
    for stream_index in range(stream_count):
        scenario = scenario_names[stream_index % len(scenario_names)]
        seed = repetition * 10000 + stream_index
        frame, _ = generate_scenario(source, scenario, seed)
        records.append(frame.to_dict(orient="records"))

    if memory_samples < 1:
        raise ValueError("memory_samples must be at least one")

    def execute_once(sample_limit: int = -1) -> Dict[str, int]:
        controllers = [
            build_experiment_controller(controller_name)
            for _ in range(stream_count)
        ]
        fallback_states = [EDASCState() for _ in range(stream_count)]
        sent_msgs = 0
        total_bytes = 0
        row_count = (
            len(records[0])
            if sample_limit < 0
            else min(len(records[0]), sample_limit)
        )
        for row_index in range(row_count):
            for stream_index, controller in enumerate(controllers):
                decision = controller.step(records[stream_index][row_index])
                state = getattr(
                    controller,
                    "state",
                    fallback_states[stream_index],
                )
                transmission = build_transmission(
                    decision["sample"],
                    mode=decision["mode"],
                    event=decision["event"],
                    features=decision["features"],
                    state=state,
                    window_len=decision["window_len"],
                )
                emit_override = decision.get("emit")
                if emit_override is not None and not emit_override:
                    transmission["emitted"] = False
                    transmission["bytes_sent"] = 0
                sent_msgs += int(transmission["emitted"])
                total_bytes += int(transmission["bytes_sent"])
        return {
            "sent_msgs": sent_msgs,
            "total_bytes": total_bytes,
        }

    started = perf_counter()
    totals = execute_once()
    wall_time_s = perf_counter() - started

    tracemalloc.start()
    try:
        execute_once(memory_samples)
        peak_memory_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    samples = stream_count * len(records[0])
    return {
        "controller": controller_name,
        "stream_count": int(stream_count),
        "repetition": int(repetition),
        "samples": int(samples),
        "wall_time_s": float(wall_time_s),
        "throughput_samples_s": float(samples / wall_time_s),
        "processing_time_per_sample_us": float(wall_time_s * 1e6 / samples),
        "peak_memory_bytes": int(peak_memory_bytes),
        "peak_memory_per_stream_bytes": float(
            peak_memory_bytes / stream_count
        ),
        "memory_profile_samples_per_stream": int(
            min(memory_samples, len(records[0]))
        ),
        "sent_msgs": int(totals["sent_msgs"]),
        "total_bytes_sent": int(totals["total_bytes"]),
    }


def run_scalability(
    source: pd.DataFrame,
    *,
    controllers: Sequence[str],
    stream_counts: Sequence[int],
    repetitions: int,
    memory_samples: int = 600,
) -> pd.DataFrame:
    rows = []
    for controller in controllers:
        for stream_count in stream_counts:
            for repetition in range(repetitions):
                print(
                    f"Scalability: {controller}, streams={stream_count}, "
                    f"repetition={repetition + 1}/{repetitions}",
                    flush=True,
                )
                rows.append(
                    run_scalability_trial(
                        source,
                        controller_name=controller,
                        stream_count=int(stream_count),
                        repetition=repetition,
                        memory_samples=memory_samples,
                    )
                )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run simulated rule-based/EDASC multi-stream scalability trials."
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
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=("rule-based", "edasc"),
        default=["rule-based", "edasc"],
    )
    parser.add_argument(
        "--stream-counts",
        nargs="+",
        type=int,
        default=[1, 10, 50, 100],
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--memory-samples",
        type=int,
        default=600,
        help=(
            "Samples per stream used to fill controller state for the separate "
            "heap profile (default: 600)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_trace(args.input)
    runs = run_scalability(
        source,
        controllers=args.controllers,
        stream_counts=args.stream_counts,
        repetitions=args.repetitions,
        memory_samples=args.memory_samples,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "scalability_runs.csv", index=False)
    summary = aggregate_metrics(
        runs,
        group_columns=("controller", "stream_count"),
    )
    summary.to_csv(args.output_dir / "scalability_summary.csv", index=False)
    (args.output_dir / "scalability_metadata.json").write_text(
        json.dumps(
            {
                "controllers": list(args.controllers),
                "stream_counts": [int(value) for value in args.stream_counts],
                "repetitions": int(args.repetitions),
                "memory_samples_per_stream": int(args.memory_samples),
                "note": (
                    "Streams are independent controller instances replayed "
                    "sequentially and interleaved on one simulation process. "
                    "Throughput uses the full trace. Traced heap uses the first "
                    "memory_samples samples, sufficient to fill the default "
                    "600-sample drift reference."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Scalability runs: {len(runs)}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
