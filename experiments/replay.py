import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from edasc.config import EDASCConfig
from edasc.controllers.rule_based import RuleBasedController
from edasc.payload import build_transmission


REQUIRED_COLUMNS = [
    "t_s",
    "seq",
    "airTempC",
    "airRH",
    "solarRad_Wm2",
    "wind_mps",
    "vpd_kPa",
    "soilVWC",
    "leafTempC",
    "leafWetness",
]


def load_trace(path: Path) -> pd.DataFrame:
    """Load and validate a trace without using its inherited event labels."""

    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = frame.copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    if frame.empty:
        raise ValueError("The trace contains no valid samples")
    return frame


def summarize(log: pd.DataFrame) -> Dict[str, Any]:
    """Build the baseline summary used by tests and later experiments."""

    transitions = int((log["mode"].shift(1) != log["mode"]).sum() - 1)
    return {
        "samples": int(len(log)),
        "sent_msgs": int(log["emitted"].sum()),
        "total_bytes_sent": int(log["bytes_sent"].sum()),
        "total_bytes_calc": int(log["bytes_calc"].sum()),
        "mode_counts": {
            key: int(value) for key, value in log["mode"].value_counts().items()
        },
        "event_counts": {
            key: int(value) for key, value in log["event"].value_counts().items()
        },
        "bytes_by_mode": {
            key: int(value)
            for key, value in log.groupby("mode")["bytes_sent"].sum().items()
        },
        "mode_transitions": transitions,
    }


def run_replay(
    frame: pd.DataFrame,
    *,
    config: Optional[EDASCConfig] = None,
    l0_emit_every: int = 5,
) -> pd.DataFrame:
    """Replay a trace deterministically, with no wall-clock delay or web stack."""

    controller = RuleBasedController(config=config)
    rows = []

    for record in frame.to_dict(orient="records"):
        decision = controller.step(record)
        transmission = build_transmission(
            decision["sample"],
            mode=decision["mode"],
            event=decision["event"],
            features=decision["features"],
            state=controller.state,
            window_len=decision["window_len"],
            l0_emit_every=l0_emit_every,
        )
        services = transmission["services"]
        rows.append(
            {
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
            }
        )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay the deterministic rule-based baseline offline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/legacy/vineyard_trace.csv"),
        help="Input trace (default: data/legacy/vineyard_trace.csv)",
    )
    parser.add_argument(
        "--out-log",
        type=Path,
        default=Path("results/edasc_baseline/log.csv"),
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("results/edasc_baseline/summary.json"),
    )
    parser.add_argument("--window-s", type=int, default=30)
    parser.add_argument("--cooldown-s", type=int, default=30)
    parser.add_argument("--burst-s", type=int, default=120)
    parser.add_argument("--warning-vwc", type=float, default=0.20)
    parser.add_argument("--critical-vwc", type=float, default=0.16)
    parser.add_argument("--warning-vpd", type=float, default=0.65)
    parser.add_argument("--critical-vpd", type=float, default=0.90)
    parser.add_argument("--l0-emit-every", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EDASCConfig(
        window_s=args.window_s,
        cooldown_s=args.cooldown_s,
        burst_s=args.burst_s,
        warning_vwc=args.warning_vwc,
        critical_vwc=args.critical_vwc,
        warning_vpd=args.warning_vpd,
        critical_vpd=args.critical_vpd,
    )

    frame = load_trace(args.input)
    log = run_replay(
        frame,
        config=config,
        l0_emit_every=max(1, args.l0_emit_every),
    )
    summary = summarize(log)

    args.out_log.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(args.out_log, index=False)
    args.out_summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(f"Processed {summary['samples']} samples")
    print(f"Log: {args.out_log}")
    print(f"Summary: {args.out_summary}")


if __name__ == "__main__":
    main()
