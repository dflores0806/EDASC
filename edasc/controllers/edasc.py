from typing import Any, Dict, List, Mapping, Optional

from edasc.config import AdaptiveConfig, EDASCConfig
from edasc.detectors import (
    MultisignalDriftDetector,
    RollingMultivariateDetector,
    highest_severity,
)
from edasc.features import compute_features
from edasc.payload import active_services_for_mode
from edasc.samples import normalize_sample
from edasc.state import EDASCState

from .base import BaseController
from .rule_based import detect_event, policy


class EDASCController(BaseController):
    """Hybrid EDASC controller with independently switchable components."""

    def __init__(
        self,
        *,
        edasc_config: Optional[EDASCConfig] = None,
        adaptive_config: Optional[AdaptiveConfig] = None,
        enable_rules: bool = True,
        enable_anomaly: bool = True,
        enable_drift: bool = True,
    ):
        if not any((enable_rules, enable_anomaly, enable_drift)):
            raise ValueError("At least one decision component must be enabled")
        if enable_drift and not enable_anomaly:
            raise ValueError("Drift detection requires the anomaly standardizer")

        self.edasc_config = edasc_config or EDASCConfig()
        self.adaptive_config = adaptive_config or AdaptiveConfig()
        self.enable_rules = bool(enable_rules)
        self.enable_anomaly = bool(enable_anomaly)
        self.enable_drift = bool(enable_drift)
        self.reset()

    def reset(self) -> None:
        self.state = EDASCState()
        self.window: List[Dict[str, float]] = []
        self.anomaly_detector = RollingMultivariateDetector(self.adaptive_config)
        self.drift_detector = MultisignalDriftDetector(self.adaptive_config)
        self.drift_active_until_t = -1e9

    def _rule_severity(self, features: Mapping[str, float]) -> str:
        if not self.enable_rules or not features:
            return "NORMAL"
        return detect_event(features, self.edasc_config)

    def step(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        normalized = normalize_sample(sample)
        t_now = normalized["t_s"]

        self.window.append(normalized)
        t_min = t_now - self.edasc_config.window_s
        while self.window and self.window[0]["t_s"] < t_min:
            self.window.pop(0)
        features = compute_features(self.window) if len(self.window) >= 5 else {}
        rule_severity = self._rule_severity(features)

        anomaly = self.anomaly_detector.step(normalized)
        anomaly_severity = (
            anomaly.severity if self.enable_anomaly else "NORMAL"
        )

        drift_detected = False
        changed_signals: List[str] = []
        if self.enable_drift and anomaly.severity != "WARMUP":
            drift_result = self.drift_detector.update(normalized)
            drift_detected = bool(drift_result["detected"])
            changed_signals = list(drift_result["changed_signals"])
            if drift_detected:
                self.drift_active_until_t = (
                    t_now + self.adaptive_config.drift_hold_s
                )
                self.anomaly_detector.start_recalibration()
                self.drift_detector.reset()

        drift_active = self.enable_drift and t_now < self.drift_active_until_t
        drift_severity = "WARNING" if drift_active else "NORMAL"
        combined = highest_severity(
            (rule_severity, anomaly_severity, drift_severity)
        )
        mode = policy(combined, t_now, self.state, self.edasc_config)

        active_sources = []
        if rule_severity == combined and combined != "NORMAL":
            active_sources.append("rules")
        if anomaly_severity == combined and combined != "NORMAL":
            active_sources.append("anomaly")
        if drift_severity == combined and combined != "NORMAL":
            active_sources.append("drift")
        decision_source = "+".join(active_sources) if active_sources else "nominal"

        event = "WARMUP" if (
            anomaly.severity == "WARMUP"
            and not self.enable_rules
            and combined == "NORMAL"
        ) else combined

        return {
            "sample": normalized,
            "features": features,
            "event": event,
            "mode": mode,
            "window_len": len(self.window),
            "services": active_services_for_mode(mode),
            "emit": None,
            "decision_source": decision_source,
            "rule_severity": rule_severity,
            "anomaly_severity": anomaly_severity,
            "anomaly_raw_severity": anomaly.raw_severity,
            "anomaly_score": anomaly.score,
            "anomalous_components": anomaly.anomalous_components,
            "drift_detected": drift_detected,
            "drift_active": drift_active,
            "drift_signals": ",".join(changed_signals),
            "recalibrating": anomaly.recalibrating,
            "reference_size": anomaly.reference_size,
        }
