import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Dict

import pandas as pd

from edasc.controllers.adaptive import AdaptiveStatisticalController
from edasc.controllers.base import BaseController
from edasc.controllers.edasc import EDASCController
from edasc.controllers.fixed import FixedL2Controller
from edasc.controllers.periodic import PeriodicSamplingController
from edasc.controllers.rule_based import RuleBasedController
from edasc.payload import build_transmission
from edasc.state import EDASCState
from experiments.replay import load_trace, summarize


LABEL_COLUMNS = (
    "ground_truth",
    "episode_id",
    "severity",
    "scenario",
    "drift_type",
    "regime",
    "seed",
)

ADAPTIVE_COLUMNS = (
    "rule_severity",
    "anomaly_severity",
    "anomaly_raw_severity",
    "anomaly_score",
    "anomalous_components",
    "drift_detected",
    "drift_active",
    "drift_signals",
    "recalibrating",
    "reference_size",
)


def run_controller(
    frame: pd.DataFrame,
    controller: BaseController,
    *,
    l0_emit_every: int = 5,
) -> pd.DataFrame:
    """Replay any phase-2 controller with common payload accounting."""

    controller.reset()
    fallback_state = EDASCState()
    rows = []

    for record in frame.to_dict(orient="records"):
        started_ns = perf_counter_ns()
        decision = controller.step(record)
        processing_time_ns = perf_counter_ns() - started_ns
        state = getattr(controller, "state", fallback_state)
        adaptive_metadata = (
            {
                "rule_severity": decision["rule_severity"],
                "anomaly_severity": decision["anomaly_severity"],
                "anomaly_score": round(float(decision["anomaly_score"]), 6),
                "drift_detected": bool(decision["drift_detected"]),
                "decision_source": decision["decision_source"],
            }
            if "anomaly_score" in decision
            else None
        )
        transmission = build_transmission(
            decision["sample"],
            mode=decision["mode"],
            event=decision["event"],
            features=decision["features"],
            state=state,
            window_len=decision["window_len"],
            l0_emit_every=l0_emit_every,
            metadata=adaptive_metadata,
        )

        emit_override = decision.get("emit")
        if emit_override is not None and not emit_override:
            transmission["emitted"] = False
            transmission["bytes_sent"] = 0

        services = decision["services"]
        row = {
            "t_s": decision["sample"]["t_s"],
            "seq": decision["sample"]["seq"],
            "mode": decision["mode"],
            "event": decision["event"],
            "emitted": int(transmission["emitted"]),
            "bytes_sent": int(transmission["bytes_sent"]),
            "bytes_calc": int(transmission["bytes_calc"]),
            "feature_service": int(services["feature_service"]),
            "anomaly_service": int(services["anomaly_service"]),
            "forensic_logger": int(services["forensic_logger"]),
            "decision_source": decision["decision_source"],
            "processing_time_ns": int(processing_time_ns),
        }
        for column in ADAPTIVE_COLUMNS:
            if column in decision:
                row[column] = decision[column]
        for column in LABEL_COLUMNS:
            if column in record:
                row[column] = record[column]
        rows.append(row)

    return pd.DataFrame(rows)


def build_controller(name: str, period_s: float) -> BaseController:
    if name == "fixed-l2":
        return FixedL2Controller()
    if name == "periodic":
        return PeriodicSamplingController(period_s=period_s)
    if name == "rule-based":
        return RuleBasedController()
    if name == "adaptive":
        return AdaptiveStatisticalController()
    if name == "edasc":
        return EDASCController()
    raise ValueError(f"Unknown controller: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an EDASC or comparison controller on a common trace."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/legacy/vineyard_trace.csv"),
    )
    parser.add_argument(
        "--controller",
        choices=("fixed-l2", "periodic", "rule-based", "adaptive", "edasc"),
        required=True,
    )
    parser.add_argument(
        "--period-s",
        type=float,
        default=5.0,
        help="Periodic interval in seconds (used only by periodic).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/baselines"))
    parser.add_argument("--l0-emit-every", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_trace(args.input)
    controller = build_controller(args.controller, args.period_s)
    log = run_controller(
        frame,
        controller,
        l0_emit_every=max(1, args.l0_emit_every),
    )
    summary: Dict[str, Any] = summarize(log)
    summary["controller"] = args.controller
    if args.controller == "periodic":
        summary["period_s"] = args.period_s

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"periodic_{args.period_s:g}s"
        if args.controller == "periodic"
        else args.controller.replace("-", "_")
    )
    log_path = args.output_dir / f"{stem}_log.csv"
    summary_path = args.output_dir / f"{stem}_summary.json"
    log.to_csv(log_path, index=False)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(f"Controller: {args.controller}")
    print(f"Processed: {summary['samples']} samples")
    print(f"Emitted: {summary['sent_msgs']} messages")
    print(f"Bytes sent: {summary['total_bytes_sent']}")
    print(f"Log: {log_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
