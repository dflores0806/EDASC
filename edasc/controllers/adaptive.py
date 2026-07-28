from typing import Optional

from edasc.config import AdaptiveConfig, EDASCConfig

from .edasc import EDASCController


class AdaptiveStatisticalController(EDASCController):
    """Statistical anomaly-and-drift baseline without agronomic rules."""

    def __init__(
        self,
        *,
        edasc_config: Optional[EDASCConfig] = None,
        adaptive_config: Optional[AdaptiveConfig] = None,
    ):
        super().__init__(
            edasc_config=edasc_config,
            adaptive_config=adaptive_config,
            enable_rules=False,
            enable_anomaly=True,
            enable_drift=True,
        )
