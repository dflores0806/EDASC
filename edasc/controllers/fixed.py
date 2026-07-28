from typing import Any, Dict, List, Mapping, Optional

from edasc.config import EDASCConfig
from edasc.features import compute_features
from edasc.payload import active_services_for_mode
from edasc.samples import normalize_sample

from .base import BaseController


class FixedL2Controller(BaseController):
    """Static baseline that sends every raw sample at maximum fidelity."""

    def __init__(self, config: Optional[EDASCConfig] = None):
        self.config = config or EDASCConfig()
        self.reset()

    def reset(self) -> None:
        self.window: List[Dict[str, float]] = []

    def step(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        normalized = normalize_sample(sample)
        self.window.append(normalized)
        t_min = normalized["t_s"] - self.config.window_s
        while self.window and self.window[0]["t_s"] < t_min:
            self.window.pop(0)

        features = compute_features(self.window) if len(self.window) >= 5 else {}
        return {
            "sample": normalized,
            "features": features,
            "event": "FIXED",
            "mode": "L2",
            "window_len": len(self.window),
            "services": active_services_for_mode("L2"),
            "emit": True,
            "decision_source": "fixed_l2",
        }
