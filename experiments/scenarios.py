import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from experiments.replay import REQUIRED_COLUMNS, load_trace


SCENARIOS = {
    "S0": "nominal",
    "S1": "threshold_events",
    "S2": "multivariate_anomalies",
    "S3": "abrupt_drift",
    "S4": "gradual_drift",
}


@dataclass(frozen=True)
class Episode:
    episode_id: str
    kind: str
    severity: str
    start_idx: int
    end_idx: int
    start_t_s: float
    end_t_s: float
    drift_type: str = "none"
    affected_end_idx: int = -1


def _safe_scale(
    values: pd.Series,
    lower: float,
    upper: float,
) -> pd.Series:
    """Robustly map a signal into a closed interval while preserving its shape."""

    numeric = values.astype(float)
    q_low = float(numeric.quantile(0.01))
    q_high = float(numeric.quantile(0.99))
    if q_high <= q_low:
        return pd.Series(
            np.full(len(numeric), (lower + upper) / 2.0),
            index=values.index,
        )
    scaled = (numeric.clip(q_low, q_high) - q_low) / (q_high - q_low)
    return lower + scaled * (upper - lower)


def make_nominal_base(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a controller-independent nominal trace from the frozen input.

    The original temporal patterns are retained, but VPD and VWC are mapped to
    bands that cannot trigger the published EDASC value or slope thresholds.
    """

    base = frame.copy()
    if "event" in base.columns:
        base = base.rename(columns={"event": "legacy_event"})

    base["vpd_kPa"] = _safe_scale(base["vpd_kPa"], 0.30, 0.50)
    base["soilVWC"] = _safe_scale(base["soilVWC"], 0.25, 0.268)
    return base


def _initialise_labels(frame: pd.DataFrame, scenario: str, seed: int) -> pd.DataFrame:
    labelled = frame.copy()
    labelled["ground_truth"] = "NORMAL"
    labelled["episode_id"] = "NONE"
    labelled["severity"] = "NONE"
    labelled["scenario"] = scenario
    labelled["drift_type"] = "none"
    labelled["regime"] = "nominal"
    labelled["seed"] = int(seed)
    return labelled


def _bounded_start(
    rng: np.random.Generator,
    n_rows: int,
    anchor: float,
    duration: int,
    jitter_fraction: float = 0.025,
) -> int:
    jitter = int(rng.integers(
        -max(1, round(n_rows * jitter_fraction)),
        max(2, round(n_rows * jitter_fraction) + 1),
    ))
    return max(0, min(n_rows - duration, int(round(n_rows * anchor)) + jitter))


def _mark_episode(
    frame: pd.DataFrame,
    *,
    scenario: str,
    number: int,
    kind: str,
    severity: str,
    start: int,
    end: int,
    drift_type: str = "none",
    affected_end: int = -1,
) -> Episode:
    if not 0 <= start < end <= len(frame):
        raise ValueError(f"Invalid episode bounds: [{start}, {end})")

    episode_id = f"{scenario}-E{number}"
    idx = frame.index[start:end]
    frame.loc[idx, "ground_truth"] = kind.upper()
    frame.loc[idx, "episode_id"] = episode_id
    frame.loc[idx, "severity"] = severity
    if drift_type != "none":
        frame.loc[idx, "drift_type"] = drift_type

    return Episode(
        episode_id=episode_id,
        kind=kind,
        severity=severity,
        start_idx=start,
        end_idx=end,
        start_t_s=float(frame.iloc[start]["t_s"]),
        end_t_s=float(frame.iloc[end - 1]["t_s"]),
        drift_type=drift_type,
        affected_end_idx=affected_end,
    )


def _inject_threshold_events(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> List[Episode]:
    episodes: List[Episode] = []
    definitions: Sequence[Tuple[float, int, str, str]] = (
        (0.18, 60, "high_vpd", "CRITICAL"),
        (0.48, 75, "low_vwc", "CRITICAL"),
        (0.78, 60, "combined_warning", "WARNING"),
    )

    for number, (anchor, duration, kind, severity) in enumerate(definitions, 1):
        start = _bounded_start(rng, len(frame), anchor, duration)
        end = start + duration
        idx = frame.index[start:end]

        if kind == "high_vpd":
            noise = rng.normal(0.0, 0.015, duration)
            frame.loc[idx, "vpd_kPa"] = np.clip(1.02 + noise, 0.98, 1.08)
        elif kind == "low_vwc":
            noise = rng.normal(0.0, 0.002, duration)
            frame.loc[idx, "soilVWC"] = np.clip(0.145 + noise, 0.138, 0.152)
        else:
            frame.loc[idx, "vpd_kPa"] = np.clip(
                0.72 + rng.normal(0.0, 0.01, duration),
                0.68,
                0.76,
            )
            frame.loc[idx, "soilVWC"] = np.clip(
                0.19 + rng.normal(0.0, 0.002, duration),
                0.182,
                0.198,
            )

        episodes.append(
            _mark_episode(
                frame,
                scenario="S1",
                number=number,
                kind=kind,
                severity=severity,
                start=start,
                end=end,
            )
        )
    return episodes


def _inject_multivariate_anomalies(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> List[Episode]:
    episodes: List[Episode] = []
    definitions: Sequence[Tuple[float, int, str, str]] = (
        (0.30, 90, "hot_dry_canopy_pattern", "WARNING"),
        (0.70, 90, "wet_windy_canopy_pattern", "CRITICAL"),
    )

    for number, (anchor, duration, kind, severity) in enumerate(definitions, 1):
        start = _bounded_start(rng, len(frame), anchor, duration)
        end = start + duration
        idx = frame.index[start:end]
        taper = np.sin(np.linspace(0.0, np.pi, duration))

        if kind == "hot_dry_canopy_pattern":
            # Create a canopy/air-temperature relationship that is unusual
            # while every raw variable remains within its nominal global
            # range. This is intentionally not another threshold event.
            frame.loc[idx, "airTempC"] += 0.4 * taper
            frame.loc[idx, "airRH"] -= 2.0 * taper
            frame.loc[idx, "leafTempC"] += 3.8 * taper
            frame.loc[idx, "solarRad_Wm2"] += 20.0 * taper
        else:
            # Wet leaves under drying wind and without a matching humidity
            # increase form an abnormal combination, not an extreme value.
            frame.loc[idx, "airTempC"] -= 0.8 * taper
            frame.loc[idx, "airRH"] -= 5.0 * taper
            frame.loc[idx, "wind_mps"] += 1.2 * taper
            frame.loc[idx, "leafWetness"] += 0.28 * taper

        frame.loc[idx, "airRH"] = frame.loc[idx, "airRH"].clip(0.0, 100.0)
        frame.loc[idx, "solarRad_Wm2"] = frame.loc[idx, "solarRad_Wm2"].clip(
            lower=0.0
        )
        frame.loc[idx, "leafWetness"] = frame.loc[idx, "leafWetness"].clip(
            0.0, 1.0
        )

        episodes.append(
            _mark_episode(
                frame,
                scenario="S2",
                number=number,
                kind=kind,
                severity=severity,
                start=start,
                end=end,
            )
        )
    return episodes


def _inject_abrupt_drift(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> List[Episode]:
    start = _bounded_start(rng, len(frame), 0.55, 180, jitter_fraction=0.04)
    affected_end = len(frame)
    idx = frame.index[start:affected_end]

    # Abrupt sensor-relation drift: the canopy channel acquires a persistent
    # offset that is not mirrored by the air-temperature channel.
    frame.loc[idx, "airTempC"] += 0.4
    frame.loc[idx, "airRH"] = (frame.loc[idx, "airRH"] - 1.0).clip(0.0, 100.0)
    frame.loc[idx, "leafTempC"] += 3.2
    frame.loc[idx, "wind_mps"] += 0.35
    frame.loc[idx, "drift_type"] = "abrupt"
    frame.loc[idx, "regime"] = "post_drift"

    detection_end = min(len(frame), start + 180)
    return [
        _mark_episode(
            frame,
            scenario="S3",
            number=1,
            kind="drift_onset",
            severity="WARNING",
            start=start,
            end=detection_end,
            drift_type="abrupt",
            affected_end=affected_end,
        )
    ]


def _inject_gradual_drift(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> List[Episode]:
    start = _bounded_start(rng, len(frame), 0.28, 1200, jitter_fraction=0.025)
    duration = max(600, int(round(len(frame) * 0.32)))
    end = min(len(frame), start + duration)
    ramp = np.linspace(0.0, 1.0, end - start)
    idx = frame.index[start:end]

    # Gradual relation drift with a slowly increasing canopy-temperature bias.
    frame.loc[idx, "airTempC"] += 0.5 * ramp
    frame.loc[idx, "airRH"] = (
        frame.loc[idx, "airRH"] - 1.2 * ramp
    ).clip(0.0, 100.0)
    frame.loc[idx, "leafTempC"] += 3.8 * ramp
    frame.loc[idx, "wind_mps"] += 0.45 * ramp
    frame.loc[idx, "drift_type"] = "gradual"
    frame.loc[idx, "regime"] = "transition"

    if end < len(frame):
        post_idx = frame.index[end:]
        frame.loc[post_idx, "airTempC"] += 0.5
        frame.loc[post_idx, "airRH"] = (
            frame.loc[post_idx, "airRH"] - 1.2
        ).clip(0.0, 100.0)
        frame.loc[post_idx, "leafTempC"] += 3.8
        frame.loc[post_idx, "wind_mps"] += 0.45
        frame.loc[post_idx, "drift_type"] = "gradual"
        frame.loc[post_idx, "regime"] = "post_drift"

    return [
        _mark_episode(
            frame,
            scenario="S4",
            number=1,
            kind="gradual_drift",
            severity="WARNING",
            start=start,
            end=end,
            drift_type="gradual",
            affected_end=len(frame),
        )
    ]


def generate_scenario(
    source: pd.DataFrame,
    scenario: str,
    seed: int,
) -> Tuple[pd.DataFrame, List[Episode]]:
    """Generate one reproducible scenario without executing any controller."""

    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    required = [column for column in REQUIRED_COLUMNS if column not in source.columns]
    if required:
        raise ValueError(f"Missing required columns: {required}")

    rng = np.random.default_rng(seed)
    frame = _initialise_labels(make_nominal_base(source), scenario, seed)

    if scenario == "S0":
        episodes: List[Episode] = []
    elif scenario == "S1":
        episodes = _inject_threshold_events(frame, rng)
    elif scenario == "S2":
        episodes = _inject_multivariate_anomalies(frame, rng)
    elif scenario == "S3":
        episodes = _inject_abrupt_drift(frame, rng)
    else:
        episodes = _inject_gradual_drift(frame, rng)

    return frame, episodes


def generate_suite(
    source: pd.DataFrame,
    output_dir: Path,
    seeds: Sequence[int],
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, object] = {
        "source_rows": int(len(source)),
        "seeds": [int(seed) for seed in seeds],
        "scenarios": [],
    }
    records: List[Dict[str, object]] = []

    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for scenario, name in SCENARIOS.items():
            frame, episodes = generate_scenario(source, scenario, seed)
            filename = f"{scenario}_{name}.csv"
            frame.to_csv(seed_dir / filename, index=False)
            records.append(
                {
                    "scenario": scenario,
                    "name": name,
                    "seed": int(seed),
                    "file": (Path(f"seed_{seed}") / filename).as_posix(),
                    "rows": int(len(frame)),
                    "event_samples": int((frame["ground_truth"] != "NORMAL").sum()),
                    "episodes": [asdict(episode) for episode in episodes],
                }
            )

    manifest["scenarios"] = records
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate controller-independent EDASC evaluation scenarios."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/legacy/vineyard_trace.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/generated"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = load_trace(args.input)
    manifest = generate_suite(source, args.output_dir, args.seeds)
    print(f"Generated {len(manifest['scenarios'])} scenario traces")
    print(f"Seeds: {', '.join(str(seed) for seed in manifest['seeds'])}")
    print(f"Manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
