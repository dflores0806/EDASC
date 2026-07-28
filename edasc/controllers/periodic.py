from typing import Any, Dict, List, Mapping, Optional

from edasc.config import EDASCConfig
from edasc.features import compute_features
from edasc.payload import active_services_for_mode
from edasc.samples import normalize_sample

from .base import BaseController


class PeriodicSamplingController(BaseController):
    """Transmit a full raw sample at a fixed time interval."""

    def __init__(
        self,
        period_s: float = 5.0,
        config: Optional[EDASCConfig] = None,
    ):
        if period_s <= 0:
            raise ValueError("period_s must be greater than zero")
        self.period_s = float(period_s)
        self.config = config or EDASCConfig()
        self.reset()

    def reset(self) -> None:
        self.next_emit_t = None
        self.window: List[Dict[str, float]] = []

    def step(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        normalized = normalize_sample(sample)
        t_now = normalized["t_s"]
        self.window.append(normalized)
        t_min = t_now - self.config.window_s
        while self.window and self.window[0]["t_s"] < t_min:
            self.window.pop(0)
        features = compute_features(self.window) if len(self.window) >= 5 else {}

        if self.next_emit_t is None:
            emit = True
            self.next_emit_t = t_now + self.period_s
        elif t_now + 1e-12 >= self.next_emit_t:
            emit = True
            while self.next_emit_t <= t_now + 1e-12:
                self.next_emit_t += self.period_s
        else:
            emit = False

        return {
            "sample": normalized,
            "features": features,
            "event": "PERIODIC",
            "mode": "L2",
            "window_len": len(self.window),
            "services": active_services_for_mode("L2") if emit else {
                "feature_service": False,
                "anomaly_service": False,
                "forensic_logger": False,
            },
            "emit": emit,
            "decision_source": "periodic_sampling",
        }
