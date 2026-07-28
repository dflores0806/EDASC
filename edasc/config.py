from dataclasses import dataclass
from typing import Tuple


@dataclass
class EDASCConfig:
    """Configuration of the deterministic rule-based component."""

    window_s: int = 30
    cooldown_s: int = 30
    burst_s: int = 120

    warning_vwc: float = 0.20
    critical_vwc: float = 0.16
    warning_vpd: float = 0.65
    critical_vpd: float = 0.90


@dataclass(frozen=True)
class AdaptiveConfig:
    """Configuration of the lightweight statistical EDASC components.

    The defaults are deliberately fixed in code. They are smoke-test values,
    not claimed optima; the journal evaluation will vary the main parameters
    in a separate sensitivity analysis.
    """

    reference_window: int = 120
    warmup_samples: int = 60
    warning_score: float = 1.90
    critical_score: float = 3.00
    component_z_threshold: float = 2.0
    warning_components: int = 2
    critical_components: int = 4
    warning_persistence: int = 5
    critical_persistence: int = 4
    relation_warning_names: Tuple[str, ...] = ("canopy_air_delta",)
    relation_z_threshold: float = 2.0

    ph_delta: float = 0.005
    ph_threshold: float = 20.0
    ph_min_samples: int = 30
    drift_confirmations: int = 1
    drift_reference_samples: int = 600
    drift_mean_window: int = 60
    drift_confirmation_delay: int = 120
    drift_shift_threshold: float = 3.0
    drift_hold_s: int = 120
    recalibration_samples: int = 90

    signal_names: Tuple[str, ...] = (
        "airTempC",
        "airRH",
        "solarRad_Wm2",
        "wind_mps",
        "vpd_kPa",
        "soilVWC",
        "leafTempC",
        "leafWetness",
        "canopy_air_delta",
        "wetness_humidity_gap",
    )
    scale_floors: Tuple[float, ...] = (
        0.50,
        2.00,
        25.0,
        0.15,
        0.02,
        0.002,
        0.50,
        0.02,
        0.15,
        0.03,
    )
    drift_signal_names: Tuple[str, ...] = (
        "canopy_air_delta",
        "wind_mps",
    )
