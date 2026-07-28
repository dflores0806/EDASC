"""Execute the main, ablation, and sensitivity EDASC experiments."""

import argparse
import json
import platform
import subprocess
import sys
import tracemalloc
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from edasc.config import AdaptiveConfig, EDASCConfig
from edasc.controllers.adaptive import AdaptiveStatisticalController
from edasc.controllers.base import BaseController
from edasc.controllers.edasc import EDASCController
from edasc.controllers.fixed import FixedL2Controller
from edasc.controllers.periodic import PeriodicSamplingController
from edasc.controllers.rule_based import RuleBasedController
from experiments.metrics import (
    add_fixed_l2_reductions,
    aggregate_metrics,
    compute_run_metrics,
)
from experiments.replay import load_trace
from experiments.run_baselines import run_controller
from experiments.scenarios import SCENARIOS, generate_scenario


DEFAULT_SEEDS = tuple(range(10))
MAIN_CONTROLLERS = (
    "fixed-l2",
    "periodic",
    "rule-based",
    "adaptive",
    "edasc",
)
ABLATION_CONTROLLERS = (
    "rules-only",
    "anomaly-only",
    "anomaly-drift",
    "edasc",
)


def build_experiment_controller(
    name: str,
    *,
    period_s: float = 5.0,
    edasc_config: Optional[EDASCConfig] = None,
    adaptive_config: Optional[AdaptiveConfig] = None,
) -> BaseController:
    """Construct a fresh controller for one independent replay."""

    if name == "fixed-l2":
        return FixedL2Controller(config=edasc_config)
    if name == "periodic":
        return PeriodicSamplingController(
            period_s=period_s,
            config=edasc_config,
        )
    if name in {"rule-based", "rules-only"}:
        return RuleBasedController(config=edasc_config)
    if name in {"adaptive", "anomaly-drift"}:
        return AdaptiveStatisticalController(
            edasc_config=edasc_config,
            adaptive_config=adaptive_config,
        )
    if name == "anomaly-only":
        return EDASCController(
            edasc_config=edasc_config,
            adaptive_config=adaptive_config,
            enable_rules=False,
            enable_anomaly=True,
            enable_drift=False,
        )
    if name == "edasc":
        return EDASCController(
            edasc_config=edasc_config,
            adaptive_config=adaptive_config,
        )
    raise ValueError(f"Unknown experiment controller: {name}")


def profile_controller(
    frame: pd.DataFrame,
    controller: BaseController,
    *,
    profile_memory: bool,
) -> Tuple[pd.DataFrame, float, Optional[int]]:
    """Replay one controller and optionally run a separate memory pass.

    Tracemalloc materially changes timing, so the timed log is always produced
    without tracing. Memory profiling, when requested, repeats the same
    deterministic replay and discards its timing values.
    """

    started = perf_counter()
    log = run_controller(frame, controller)
    wall_time_s = perf_counter() - started
    peak_memory = None
    if profile_memory:
        tracemalloc.start()
        try:
            run_controller(frame, controller)
            peak_memory = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return log, wall_time_s, peak_memory


def _save_log(
    log: pd.DataFrame,
    *,
    output_dir: Path,
    suite: str,
    controller: str,
    scenario: str,
    seed: int,
) -> None:
    target = output_dir / "logs" / suite / f"seed_{seed}"
    target.mkdir(parents=True, exist_ok=True)
    log.to_csv(target / f"{scenario}_{controller}.csv.gz", index=False)


def run_matrix(
    source: pd.DataFrame,
    *,
    controllers: Sequence[str],
    scenarios: Sequence[str],
    seeds: Sequence[int],
    period_s: float,
    profile_memory: bool,
    output_dir: Optional[Path] = None,
    save_logs: bool = False,
    suite: str = "main",
    edasc_config: Optional[EDASCConfig] = None,
    adaptive_config: Optional[AdaptiveConfig] = None,
    extra_fields: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Run a paired controller/scenario/seed experiment matrix."""

    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        for scenario in scenarios:
            frame, _ = generate_scenario(source, scenario, int(seed))
            for controller_name in controllers:
                controller = build_experiment_controller(
                    controller_name,
                    period_s=period_s,
                    edasc_config=edasc_config,
                    adaptive_config=adaptive_config,
                )
                log, wall_time_s, peak_memory = profile_controller(
                    frame,
                    controller,
                    profile_memory=profile_memory,
                )
                row = compute_run_metrics(
                    log,
                    controller=controller_name,
                    scenario=scenario,
                    seed=int(seed),
                    wall_time_s=wall_time_s,
                    peak_memory_bytes=peak_memory,
                    oscillation_window_s=(
                        edasc_config.cooldown_s
                        if edasc_config is not None
                        else EDASCConfig().cooldown_s
                    ),
                )
                if extra_fields:
                    row.update(extra_fields)
                rows.append(row)
                if save_logs:
                    if output_dir is None:
                        raise ValueError("output_dir is required when save_logs=True")
                    _save_log(
                        log,
                        output_dir=output_dir,
                        suite=suite,
                        controller=controller_name,
                        scenario=scenario,
                        seed=int(seed),
                    )
    return pd.DataFrame(rows)


def sensitivity_settings() -> List[Tuple[str, str, Any, EDASCConfig, AdaptiveConfig]]:
    """Return a one-factor-at-a-time sensitivity design."""

    default_edasc = EDASCConfig()
    default_adaptive = AdaptiveConfig()
    settings = [
        ("default", "default", 0, default_edasc, default_adaptive),
    ]
    for value in (60, 240):
        settings.append(
            (
                f"reference_window_{value}",
                "reference_window",
                value,
                default_edasc,
                replace(default_adaptive, reference_window=value),
            )
        )
    for value in (1.6, 2.2):
        settings.append(
            (
                f"warning_score_{value:g}",
                "warning_score",
                value,
                default_edasc,
                replace(default_adaptive, warning_score=value),
            )
        )
    for value in (3, 7):
        settings.append(
            (
                f"warning_persistence_{value}",
                "warning_persistence",
                value,
                default_edasc,
                replace(default_adaptive, warning_persistence=value),
            )
        )
    for value in (15, 60):
        settings.append(
            (
                f"cooldown_s_{value}",
                "cooldown_s",
                value,
                replace(default_edasc, cooldown_s=value),
                default_adaptive,
            )
        )
    return settings


def run_sensitivity(
    source: pd.DataFrame,
    *,
    scenarios: Sequence[str],
    seeds: Sequence[int],
    profile_memory: bool,
) -> pd.DataFrame:
    rows = []
    for setting_id, parameter, value, edasc_config, adaptive_config in (
        sensitivity_settings()
    ):
        print(f"Sensitivity setting: {setting_id}", flush=True)
        result = run_matrix(
            source,
            controllers=("edasc",),
            scenarios=scenarios,
            seeds=seeds,
            period_s=5.0,
            profile_memory=profile_memory,
            suite="sensitivity",
            edasc_config=edasc_config,
            adaptive_config=adaptive_config,
            extra_fields={
                "setting_id": setting_id,
                "parameter": parameter,
                "parameter_value": value,
            },
        )
        rows.append(result)
    sensitivity = pd.concat(rows, ignore_index=True)
    fixed = run_matrix(
        source,
        controllers=("fixed-l2",),
        scenarios=scenarios,
        seeds=seeds,
        period_s=5.0,
        profile_memory=False,
        suite="sensitivity-reference",
    )
    return add_fixed_l2_reductions(
        sensitivity,
        fixed_reference=fixed,
    ).reset_index(drop=True)


def _git_revision() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _write_metadata(
    path: Path,
    *,
    args: argparse.Namespace,
    completed_suites: Sequence[str],
) -> None:
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seeds": [int(seed) for seed in args.seeds],
        "sensitivity_seeds": [int(seed) for seed in args.sensitivity_seeds],
        "scenarios": list(args.scenarios),
        "period_s": float(args.period_s),
        "profile_memory": bool(args.profile_memory),
        "save_logs": bool(args.save_logs),
        "completed_suites": list(completed_suites),
        "edasc_config": asdict(EDASCConfig()),
        "adaptive_config": asdict(AdaptiveConfig()),
        "metric_note": (
            "Detection precision/recall/F1 apply only to controllers that "
            "raise explicit alerts and to bounded S1-S2 events. Persistent "
            "S3-S4 drift is evaluated by episode and delay. Fixed-L2 and "
            "periodic sampling are compared through observation coverage, "
            "delay, and traffic."
        ),
        "memory_note": (
            "Peak memory is traced Python heap during offline replay; it is not "
            "physical edge-device memory or energy."
        ),
    }
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible EDASC journal evaluation suites."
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
        "--suite",
        choices=("main", "ablation", "sensitivity", "all"),
        default="all",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--sensitivity-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS[:5]),
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=tuple(SCENARIOS),
        default=list(SCENARIOS),
    )
    parser.add_argument("--period-s", type=float, default=5.0)
    parser.add_argument(
        "--profile-memory",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--save-logs", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_trace(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed: List[str] = []

    if args.suite in {"main", "all"}:
        print("Running main comparison...", flush=True)
        main_runs = run_matrix(
            source,
            controllers=MAIN_CONTROLLERS,
            scenarios=args.scenarios,
            seeds=args.seeds,
            period_s=args.period_s,
            profile_memory=args.profile_memory,
            output_dir=args.output_dir,
            save_logs=args.save_logs,
            suite="main",
        )
        main_runs = add_fixed_l2_reductions(main_runs)
        _write_frame(main_runs, args.output_dir / "main_runs.csv")
        _write_frame(
            aggregate_metrics(
                main_runs,
                group_columns=("controller", "scenario"),
            ),
            args.output_dir / "main_summary_by_scenario.csv",
        )
        _write_frame(
            aggregate_metrics(main_runs, group_columns=("controller",)),
            args.output_dir / "main_summary.csv",
        )
        completed.append("main")
        print("Main comparison complete.", flush=True)

    if args.suite in {"ablation", "all"}:
        print("Running ablation...", flush=True)
        ablation = run_matrix(
            source,
            controllers=ABLATION_CONTROLLERS,
            scenarios=args.scenarios,
            seeds=args.seeds,
            period_s=args.period_s,
            profile_memory=args.profile_memory,
            output_dir=args.output_dir,
            save_logs=args.save_logs,
            suite="ablation",
        )
        fixed_reference = run_matrix(
            source,
            controllers=("fixed-l2",),
            scenarios=args.scenarios,
            seeds=args.seeds,
            period_s=args.period_s,
            profile_memory=False,
            suite="ablation-reference",
        )
        ablation = add_fixed_l2_reductions(
            ablation,
            fixed_reference=fixed_reference,
        ).reset_index(drop=True)
        _write_frame(ablation, args.output_dir / "ablation_runs.csv")
        _write_frame(
            aggregate_metrics(
                ablation,
                group_columns=("controller", "scenario"),
            ),
            args.output_dir / "ablation_summary_by_scenario.csv",
        )
        _write_frame(
            aggregate_metrics(ablation, group_columns=("controller",)),
            args.output_dir / "ablation_summary.csv",
        )
        completed.append("ablation")
        print("Ablation complete.", flush=True)

    if args.suite in {"sensitivity", "all"}:
        print("Running sensitivity analysis...", flush=True)
        sensitivity = run_sensitivity(
            source,
            scenarios=args.scenarios,
            seeds=args.sensitivity_seeds,
            profile_memory=args.profile_memory,
        )
        _write_frame(sensitivity, args.output_dir / "sensitivity_runs.csv")
        _write_frame(
            aggregate_metrics(
                sensitivity,
                group_columns=("setting_id", "parameter", "parameter_value"),
            ),
            args.output_dir / "sensitivity_summary.csv",
        )
        completed.append("sensitivity")
        print("Sensitivity analysis complete.", flush=True)

    _write_metadata(
        args.output_dir / "experiment_metadata.json",
        args=args,
        completed_suites=completed,
    )
    print(f"Completed suites: {', '.join(completed)}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
