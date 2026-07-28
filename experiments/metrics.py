"""Common metrics for the EDASC journal evaluation.

Two concepts are intentionally kept separate:

* detection quality evaluates controllers that explicitly raise WARNING or
  CRITICAL alerts;
* observation quality evaluates whether a ground-truth episode was transmitted
  at L1/L2 fidelity.

Fixed-L2 and periodic sampling are acquisition policies, not event detectors.
They therefore receive observation metrics, but their precision/recall/F1
values are reported as not applicable.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


DETECTION_CONTROLLERS = {
    "rule-based",
    "adaptive",
    "edasc",
    "rules-only",
    "anomaly-only",
    "anomaly-drift",
}

MODE_RANK = {"L0": 0, "L1": 1, "L2": 2}
ALERT_EVENTS = {"WARNING", "CRITICAL"}


def _safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _percentile(values: Iterable[float], percentile: float) -> Optional[float]:
    clean = np.asarray(
        [float(value) for value in values if pd.notna(value)],
        dtype=float,
    )
    if clean.size == 0:
        return None
    return float(np.percentile(clean, percentile))


def _episode_rows(log: pd.DataFrame) -> List[pd.DataFrame]:
    if "episode_id" not in log.columns:
        return []
    labelled = log.loc[log["episode_id"].astype(str) != "NONE"]
    return [
        episode.copy()
        for _, episode in labelled.groupby("episode_id", sort=True)
    ]


def _episode_delay(
    episode: pd.DataFrame,
    mask: pd.Series,
) -> Optional[float]:
    matches = episode.loc[mask]
    if matches.empty:
        return None
    return float(matches.iloc[0]["t_s"] - episode.iloc[0]["t_s"])


def _count_rapid_reversals(
    log: pd.DataFrame,
    *,
    window_s: float,
) -> int:
    changed = log.loc[log["mode"].ne(log["mode"].shift())].reset_index(drop=True)
    count = 0
    for index in range(2, len(changed)):
        first = changed.iloc[index - 2]
        last = changed.iloc[index]
        if (
            first["mode"] == last["mode"]
            and float(last["t_s"] - first["t_s"]) <= window_s
        ):
            count += 1
    return count


def compute_run_metrics(
    log: pd.DataFrame,
    *,
    controller: str,
    scenario: str,
    seed: int,
    wall_time_s: Optional[float] = None,
    peak_memory_bytes: Optional[int] = None,
    oscillation_window_s: float = 30.0,
) -> Dict[str, Any]:
    """Compute traffic, detection, observation, stability, and overhead metrics."""

    required = {"t_s", "mode", "event", "emitted", "bytes_sent"}
    missing = sorted(required - set(log.columns))
    if missing:
        raise ValueError(f"Missing metric columns: {missing}")
    if log.empty:
        raise ValueError("Cannot compute metrics for an empty replay log")

    duration_s = max(0.0, float(log["t_s"].iloc[-1] - log["t_s"].iloc[0]))
    duration_h = duration_s / 3600.0
    emitted = log["emitted"].astype(bool)
    mode_rank = log["mode"].map(MODE_RANK).fillna(0).astype(int)
    high_fidelity = emitted & mode_rank.ge(1)
    l2_fidelity = emitted & mode_rank.ge(2)

    if "episode_id" in log.columns:
        ground_truth_positive = log["episode_id"].astype(str).ne("NONE")
    elif "ground_truth" in log.columns:
        ground_truth_positive = log["ground_truth"].astype(str).ne("NORMAL")
    else:
        ground_truth_positive = pd.Series(False, index=log.index)

    detection_applicable = controller in DETECTION_CONTROLLERS
    sample_detection_applicable = (
        detection_applicable and scenario in {"S1", "S2"}
    )
    alert = log["event"].astype(str).isin(ALERT_EVENTS)

    metrics: Dict[str, Any] = {
        "controller": controller,
        "scenario": scenario,
        "seed": int(seed),
        "samples": int(len(log)),
        "duration_s": duration_s,
        "sent_msgs": int(emitted.sum()),
        "total_bytes_sent": int(log["bytes_sent"].sum()),
        "mean_bytes_per_emitted_msg": (
            float(log.loc[emitted, "bytes_sent"].mean())
            if emitted.any()
            else None
        ),
        "event_samples": int(ground_truth_positive.sum()),
        "event_sample_coverage": _safe_ratio(
            int((high_fidelity & ground_truth_positive).sum()),
            int(ground_truth_positive.sum()),
        ),
        "nominal_high_fidelity_rate": _safe_ratio(
            int((high_fidelity & ~ground_truth_positive).sum()),
            int((~ground_truth_positive).sum()),
        ),
        "l2_event_sample_coverage": _safe_ratio(
            int((l2_fidelity & ground_truth_positive).sum()),
            int(ground_truth_positive.sum()),
        ),
        "mode_transitions": int(log["mode"].ne(log["mode"].shift()).sum() - 1),
        "transitions_per_hour": (
            float((log["mode"].ne(log["mode"].shift()).sum() - 1) / duration_h)
            if duration_h > 0
            else None
        ),
        "rapid_reversals": _count_rapid_reversals(
            log,
            window_s=oscillation_window_s,
        ),
        "wall_time_s": float(wall_time_s) if wall_time_s is not None else None,
        "throughput_samples_s": (
            float(len(log) / wall_time_s)
            if wall_time_s is not None and wall_time_s > 0
            else None
        ),
        "peak_memory_bytes": (
            int(peak_memory_bytes) if peak_memory_bytes is not None else None
        ),
    }

    if "processing_time_ns" in log.columns:
        times = pd.to_numeric(log["processing_time_ns"], errors="coerce").dropna()
        metrics.update(
            {
                "processing_time_mean_us": (
                    float(times.mean() / 1000.0) if not times.empty else None
                ),
                "processing_time_p95_us": (
                    float(times.quantile(0.95) / 1000.0)
                    if not times.empty
                    else None
                ),
                "processing_time_p99_us": (
                    float(times.quantile(0.99) / 1000.0)
                    if not times.empty
                    else None
                ),
            }
        )

    if detection_applicable:
        tp = int((alert & ground_truth_positive).sum())
        fp = int((alert & ~ground_truth_positive).sum())
        fn = int((~alert & ground_truth_positive).sum())
        tn = int((~alert & ~ground_truth_positive).sum())
        if sample_detection_applicable:
            precision = _safe_ratio(tp, tp + fp)
            if precision is None and tp + fn > 0:
                precision = 0.0
            recall = _safe_ratio(tp, tp + fn)
            f1 = (
                float(2.0 * precision * recall / (precision + recall))
                if precision is not None
                and recall is not None
                and precision + recall > 0
                else 0.0
            )
            false_negative_rate = _safe_ratio(fn, tp + fn)
        else:
            precision = None
            recall = None
            f1 = None
            false_negative_rate = None
        false_alert_starts = int(
            (
                alert
                & ~alert.shift(fill_value=False)
                & ~ground_truth_positive
            ).sum()
        )
        metrics.update(
            {
                "detection_applicable": True,
                "sample_detection_applicable": sample_detection_applicable,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_negative_rate": false_negative_rate,
                "false_alert_samples": fp,
                "false_alert_starts": false_alert_starts,
                "false_alerts_per_hour": (
                    float(false_alert_starts / duration_h)
                    if duration_h > 0
                    else None
                ),
            }
        )
    else:
        metrics.update(
            {
                "detection_applicable": False,
                "sample_detection_applicable": False,
                "tp": None,
                "fp": None,
                "fn": None,
                "tn": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "false_negative_rate": None,
                "false_alert_samples": None,
                "false_alert_starts": None,
                "false_alerts_per_hour": None,
            }
        )

    episodes = _episode_rows(log)
    alert_delays: List[float] = []
    observation_delays: List[float] = []
    target_delays: List[float] = []
    l1_delays: List[float] = []
    l2_delays: List[float] = []
    detected_episodes = 0
    observed_episodes = 0
    target_reached_episodes = 0

    for episode in episodes:
        episode_alert = episode["event"].astype(str).isin(ALERT_EVENTS)
        episode_emitted = episode["emitted"].astype(bool)
        episode_mode = episode["mode"].map(MODE_RANK).fillna(0).astype(int)
        episode_high = episode_emitted & episode_mode.ge(1)
        episode_l2 = episode_emitted & episode_mode.ge(2)

        alert_delay = _episode_delay(episode, episode_alert)
        observation_delay = _episode_delay(episode, episode_high)
        l1_delay = observation_delay
        l2_delay = _episode_delay(episode, episode_l2)

        severity = str(episode.iloc[0].get("severity", "WARNING")).upper()
        target_mask = episode_l2 if severity == "CRITICAL" else episode_high
        target_delay = _episode_delay(episode, target_mask)

        if alert_delay is not None and detection_applicable:
            detected_episodes += 1
            alert_delays.append(alert_delay)
        if observation_delay is not None:
            observed_episodes += 1
            observation_delays.append(observation_delay)
        if target_delay is not None:
            target_reached_episodes += 1
            target_delays.append(target_delay)
        if l1_delay is not None:
            l1_delays.append(l1_delay)
        if l2_delay is not None:
            l2_delays.append(l2_delay)

    episode_count = len(episodes)
    metrics.update(
        {
            "episode_count": episode_count,
            "episode_detection_rate": (
                _safe_ratio(detected_episodes, episode_count)
                if detection_applicable
                else None
            ),
            "episode_observation_rate": _safe_ratio(
                observed_episodes,
                episode_count,
            ),
            "episode_target_reach_rate": _safe_ratio(
                target_reached_episodes,
                episode_count,
            ),
            "alert_delay_p50_s": _percentile(alert_delays, 50),
            "alert_delay_p95_s": _percentile(alert_delays, 95),
            "alert_delay_p99_s": _percentile(alert_delays, 99),
            "observation_delay_p50_s": _percentile(observation_delays, 50),
            "observation_delay_p95_s": _percentile(observation_delays, 95),
            "target_delay_p50_s": _percentile(target_delays, 50),
            "target_delay_p95_s": _percentile(target_delays, 95),
            "l1_delay_p50_s": _percentile(l1_delays, 50),
            "l1_delay_p95_s": _percentile(l1_delays, 95),
            "l2_delay_p50_s": _percentile(l2_delays, 50),
            "l2_delay_p95_s": _percentile(l2_delays, 95),
        }
    )
    return metrics


def add_fixed_l2_reductions(
    metrics: pd.DataFrame,
    *,
    fixed_reference: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Add paired traffic reductions against Fixed L2 for each trace."""

    required = {"controller", "scenario", "seed", "total_bytes_sent", "sent_msgs"}
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"Missing reduction columns: {missing}")

    reference = metrics if fixed_reference is None else fixed_reference
    fixed = (
        reference.loc[
            reference["controller"].eq("fixed-l2"),
            ["scenario", "seed", "total_bytes_sent", "sent_msgs"],
        ]
        .rename(
            columns={
                "total_bytes_sent": "fixed_l2_bytes",
                "sent_msgs": "fixed_l2_msgs",
            }
        )
        .drop_duplicates(["scenario", "seed"])
    )
    merged = metrics.merge(fixed, on=["scenario", "seed"], how="left")
    merged["traffic_reduction_vs_fixed_pct"] = (
        100.0
        * (1.0 - merged["total_bytes_sent"] / merged["fixed_l2_bytes"])
    )
    merged["message_reduction_vs_fixed_pct"] = (
        100.0 * (1.0 - merged["sent_msgs"] / merged["fixed_l2_msgs"])
    )
    return merged


def aggregate_metrics(
    metrics: pd.DataFrame,
    *,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Aggregate numeric run metrics as mean, sample SD, and normal 95% CI."""

    excluded = set(group_columns) | {
        "seed",
        "detection_applicable",
        "sample_detection_applicable",
    }
    numeric = [
        column
        for column in metrics.select_dtypes(include=[np.number]).columns
        if column not in excluded
    ]
    rows: List[Dict[str, Any]] = []
    grouped = metrics.groupby(list(group_columns), dropna=False, sort=True)
    for key, group in grouped:
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key_values))
        row["runs"] = int(len(group))
        for column in numeric:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            if values.empty:
                continue
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ci95 = float(1.96 * sd / np.sqrt(len(values))) if len(values) > 1 else 0.0
            row[f"{column}_mean"] = mean
            row[f"{column}_sd"] = sd
            row[f"{column}_ci95"] = ci95
        rows.append(row)
    return pd.DataFrame(rows)
