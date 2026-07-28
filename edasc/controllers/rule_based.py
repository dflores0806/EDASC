from typing import Any, Dict, List, Mapping, Optional

from edasc.config import EDASCConfig
from edasc.features import compute_features
from edasc.payload import active_services_for_mode
from edasc.samples import normalize_sample
from edasc.state import EDASCState

from .base import BaseController


def detect_event(features: Mapping[str, float], config: EDASCConfig) -> str:
    """Apply the deterministic agronomic rules used by the rule baseline."""

    warning = (
        features["soilVWC_min"] < config.warning_vwc
        or features["vpd_max"] > config.warning_vpd
    )
    critical = (
        features["soilVWC_min"] < config.critical_vwc
        or features["vpd_max"] > config.critical_vpd
    )

    if features["soilVWC_slope"] < -0.02:
        warning = True
    if features["vpd_slope"] > 0.25:
        warning = True

    if critical:
        return "CRITICAL"
    if warning:
        return "WARNING"
    return "NORMAL"


def policy(
    event: str,
    t_s: float,
    state: EDASCState,
    config: EDASCConfig,
) -> str:
    """Apply the burst and cooldown mode-transition policy."""

    if (
        t_s - state.last_switch_t < config.cooldown_s
        and t_s < state.burst_until_t
    ):
        return state.mode

    if event == "CRITICAL":
        state.mode = "L2"
        state.burst_until_t = t_s + config.burst_s
        state.last_switch_t = t_s
    elif event == "WARNING":
        if t_s >= state.burst_until_t:
            state.mode = "L1"
            state.last_switch_t = t_s
    elif t_s >= state.burst_until_t:
        state.mode = "L0"
        state.last_switch_t = t_s

    return state.mode


class RuleBasedController(BaseController):
    """Stateful deterministic rule-based comparison controller."""

    def __init__(self, config: Optional[EDASCConfig] = None):
        self.config = config or EDASCConfig()
        self.reset()

    def reset(self) -> None:
        self.state = EDASCState()
        self.window: List[Dict[str, float]] = []

    def step(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        normalized = normalize_sample(sample)

        self.window.append(normalized)
        t_now = normalized["t_s"]
        t_min = t_now - self.config.window_s
        while self.window and self.window[0]["t_s"] < t_min:
            self.window.pop(0)

        if len(self.window) >= 5:
            features = compute_features(self.window)
            event = detect_event(features, self.config)
            mode = policy(event, t_now, self.state, self.config)
        else:
            features = {}
            event = "WARMUP"
            mode = self.state.mode

        return {
            "sample": normalized,
            "features": features,
            "event": event,
            "mode": mode,
            "window_len": len(self.window),
            "services": active_services_for_mode(mode),
            "emit": None,
            "decision_source": "static_rules",
        }
