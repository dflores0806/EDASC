from typing import Dict, List, Mapping

import numpy as np


Sample = Mapping[str, float]


def compute_features(window: List[Sample]) -> Dict[str, float]:
    """Compute the rolling features used by the rule-based component."""

    def avg(key: str) -> float:
        return float(np.mean([row[key] for row in window]))

    def maximum(key: str) -> float:
        return float(np.max([row[key] for row in window]))

    def minimum(key: str) -> float:
        return float(np.min([row[key] for row in window]))

    def slope(key: str) -> float:
        if len(window) < 2:
            return 0.0
        return float(window[-1][key] - window[0][key])

    return {
        "airTempC_mean": avg("airTempC"),
        "airRH_mean": avg("airRH"),
        "solarRad_mean": avg("solarRad_Wm2"),
        "wind_mean": avg("wind_mps"),
        "vpd_mean": avg("vpd_kPa"),
        "vpd_max": maximum("vpd_kPa"),
        "soilVWC_mean": avg("soilVWC"),
        "soilVWC_min": minimum("soilVWC"),
        "leafTemp_mean": avg("leafTempC"),
        "leafWet_max": maximum("leafWetness"),
        "soilVWC_slope": slope("soilVWC"),
        "vpd_slope": slope("vpd_kPa"),
    }
