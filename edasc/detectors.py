from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Mapping, Optional, Sequence

import numpy as np

from edasc.config import AdaptiveConfig


SEVERITY_RANK = {
    "WARMUP": -1,
    "NORMAL": 0,
    "WARNING": 1,
    "CRITICAL": 2,
}


def statistical_signals(sample: Mapping[str, Any]) -> Dict[str, float]:
    """Build raw and relation signals used by the statistical detector."""

    air_rh_fraction = float(sample["airRH"]) / 100.0
    return {
        "airTempC": float(sample["airTempC"]),
        "airRH": float(sample["airRH"]),
        "solarRad_Wm2": float(sample["solarRad_Wm2"]),
        "wind_mps": float(sample["wind_mps"]),
        "vpd_kPa": float(sample["vpd_kPa"]),
        "soilVWC": float(sample["soilVWC"]),
        "leafTempC": float(sample["leafTempC"]),
        "leafWetness": float(sample["leafWetness"]),
        "canopy_air_delta": (
            float(sample["leafTempC"]) - float(sample["airTempC"])
        ),
        "wetness_humidity_gap": float(sample["leafWetness"]) - air_rh_fraction,
    }


@dataclass(frozen=True)
class AnomalyResult:
    severity: str
    raw_severity: str
    score: float
    anomalous_components: int
    signed_z: Dict[str, float]
    recalibrating: bool
    reference_size: int


class RollingMultivariateDetector:
    """Interpretable rolling z-score detector with persistence.

    The reference uses only samples that are not currently classified as
    anomalous. This limits contamination by injected episodes. A controlled
    recalibration can be started after a confirmed distribution change.
    """

    def __init__(self, config: Optional[AdaptiveConfig] = None):
        self.config = config or AdaptiveConfig()
        if len(self.config.signal_names) != len(self.config.scale_floors):
            raise ValueError("signal_names and scale_floors must have equal length")
        if self.config.warmup_samples < 2:
            raise ValueError("warmup_samples must be at least two")
        if self.config.reference_window < self.config.warmup_samples:
            raise ValueError(
                "reference_window must be greater than or equal to warmup_samples"
            )
        self.reset()

    def reset(self) -> None:
        self.reference: Deque[np.ndarray] = deque(
            maxlen=self.config.reference_window
        )
        self.warning_run = 0
        self.critical_run = 0
        self.recalibration_remaining = 0

    def start_recalibration(self) -> None:
        self.reference.clear()
        self.warning_run = 0
        self.critical_run = 0
        self.recalibration_remaining = self.config.recalibration_samples

    def _vector(self, sample: Mapping[str, Any]) -> np.ndarray:
        signals = statistical_signals(sample)
        return np.asarray(
            [signals[name] for name in self.config.signal_names],
            dtype=float,
        )

    def _append_reference(self, vector: np.ndarray) -> None:
        self.reference.append(vector.copy())
        if self.recalibration_remaining > 0:
            self.recalibration_remaining -= 1

    def step(self, sample: Mapping[str, Any]) -> AnomalyResult:
        vector = self._vector(sample)
        reference_size = len(self.reference)

        if reference_size < self.config.warmup_samples:
            self._append_reference(vector)
            return AnomalyResult(
                severity="WARMUP",
                raw_severity="WARMUP",
                score=0.0,
                anomalous_components=0,
                signed_z={name: 0.0 for name in self.config.signal_names},
                recalibrating=self.recalibration_remaining > 0,
                reference_size=reference_size + 1,
            )

        history = np.stack(tuple(self.reference))
        means = history.mean(axis=0)
        scales = np.maximum(
            history.std(axis=0, ddof=1),
            np.asarray(self.config.scale_floors, dtype=float),
        )
        signed = (vector - means) / scales
        absolute = np.abs(signed)
        score = float(np.sqrt(np.mean(np.square(absolute))))
        component_count = int(
            np.count_nonzero(absolute >= self.config.component_z_threshold)
        )
        z_by_name = dict(zip(self.config.signal_names, signed))
        relation_warning = any(
            abs(float(z_by_name[name])) >= self.config.relation_z_threshold
            for name in self.config.relation_warning_names
        )

        if (
            score >= self.config.critical_score
            or component_count >= self.config.critical_components
        ):
            raw_severity = "CRITICAL"
        elif (
            (
                score >= self.config.warning_score
                and component_count >= self.config.warning_components
            )
            or relation_warning
        ):
            raw_severity = "WARNING"
        else:
            raw_severity = "NORMAL"

        # Critical evidence uses a leaky counter: dense multivariate evidence
        # may contain isolated normal samples because the input is noisy, while
        # sparse nominal spikes decay before opening an L2 burst.
        self.critical_run = max(
            0,
            self.critical_run + (1 if raw_severity == "CRITICAL" else -1),
        )
        self.warning_run = (
            self.warning_run + 1
            if raw_severity in ("WARNING", "CRITICAL")
            else 0
        )

        if self.critical_run >= self.config.critical_persistence:
            severity = "CRITICAL"
        elif self.warning_run >= self.config.warning_persistence:
            severity = "WARNING"
        else:
            severity = "NORMAL"

        # The window advances continuously so ordinary trends cannot freeze an
        # obsolete reference and become permanent false alarms. Injected
        # episodes are still exposed for several windows through persistence;
        # confirmed drift explicitly clears and rebuilds the reference.
        self._append_reference(vector)

        return AnomalyResult(
            severity=severity,
            raw_severity=raw_severity,
            score=score,
            anomalous_components=component_count,
            signed_z={
                name: float(value)
                for name, value in z_by_name.items()
            },
            recalibrating=self.recalibration_remaining > 0,
            reference_size=len(self.reference),
        )


class PageHinkley:
    """Two-sided Page-Hinkley change detector for a scalar online signal."""

    def __init__(
        self,
        *,
        delta: float,
        threshold: float,
        min_samples: int,
    ):
        if threshold <= 0:
            raise ValueError("threshold must be greater than zero")
        if min_samples < 2:
            raise ValueError("min_samples must be at least two")
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_samples = int(min_samples)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.positive_sum = 0.0
        self.negative_sum = 0.0

    def update(self, value: float) -> bool:
        self.count += 1
        self.mean += (float(value) - self.mean) / self.count
        centered = float(value) - self.mean
        self.positive_sum = max(
            0.0,
            self.positive_sum + centered - self.delta,
        )
        self.negative_sum = min(
            0.0,
            self.negative_sum + centered + self.delta,
        )

        detected = (
            self.count >= self.min_samples
            and (
                self.positive_sum > self.threshold
                or -self.negative_sum > self.threshold
            )
        )
        if detected:
            self.reset()
        return detected


class MultisignalDriftDetector:
    """Delayed Page-Hinkley confirmation against a frozen nominal reference.

    A Page-Hinkley signal opens a candidate. After a fixed delay, the recent
    mean must still differ materially from the initial nominal reference. A
    transient anomaly has normally disappeared by then, whereas a persistent
    distribution shift remains. Both stages are online and interpretable.
    """

    def __init__(self, config: Optional[AdaptiveConfig] = None):
        self.config = config or AdaptiveConfig()
        scale_by_name = dict(zip(
            self.config.signal_names,
            self.config.scale_floors,
        ))
        self._detectors = {
            name: PageHinkley(
                delta=self.config.ph_delta,
                threshold=self.config.ph_threshold,
                min_samples=self.config.ph_min_samples,
            )
            for name in self.config.drift_signal_names
        }
        self._reference = {
            name: []
            for name in self.config.drift_signal_names
        }
        self._recent = {
            name: deque(maxlen=self.config.drift_mean_window)
            for name in self.config.drift_signal_names
        }
        self._candidate_due_at = {
            name: None for name in self.config.drift_signal_names
        }
        self._scale_floors = {
            name: float(scale_by_name[name])
            for name in self.config.drift_signal_names
        }
        self.samples_seen = 0

    def reset(self) -> None:
        for detector in self._detectors.values():
            detector.reset()
        for values in self._reference.values():
            values.clear()
        for recent in self._recent.values():
            recent.clear()
        for name in self._candidate_due_at:
            self._candidate_due_at[name] = None
        self.samples_seen = 0

    def _shift_score(self, name: str) -> float:
        reference = self._reference[name]
        recent = self._recent[name]
        if (
            len(reference) < self.config.drift_reference_samples
            or len(recent) < self.config.drift_mean_window
        ):
            return 0.0
        nominal = np.asarray(reference, dtype=float)
        current = np.asarray(recent, dtype=float)
        scale = max(float(nominal.std(ddof=1)), self._scale_floors[name])
        return float(abs(current.mean() - nominal.mean()) / scale)

    def update(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        signals = statistical_signals(sample)
        changed = []
        shift_scores = {}
        self.samples_seen += 1

        for name, detector in self._detectors.items():
            value = float(signals[name])
            if len(self._reference[name]) < self.config.drift_reference_samples:
                self._reference[name].append(value)
                self._recent[name].append(value)
                shift_scores[name] = 0.0
                continue

            self._recent[name].append(value)
            if (
                detector.update(value)
                and self._candidate_due_at[name] is None
            ):
                self._candidate_due_at[name] = (
                    self.samples_seen + self.config.drift_confirmation_delay
                )

            shift_score = self._shift_score(name)
            shift_scores[name] = shift_score
            due_at = self._candidate_due_at[name]
            if due_at is not None and self.samples_seen >= due_at:
                if shift_score >= self.config.drift_shift_threshold:
                    changed.append(name)
                self._candidate_due_at[name] = None

        return {
            "detected": len(changed) >= self.config.drift_confirmations,
            "changed_signals": changed,
            "shift_scores": shift_scores,
        }


def highest_severity(severities: Sequence[str]) -> str:
    """Return the highest actionable severity, ignoring warm-up markers."""

    return max(
        severities,
        key=lambda item: SEVERITY_RANK.get(item, 0),
        default="NORMAL",
    )
