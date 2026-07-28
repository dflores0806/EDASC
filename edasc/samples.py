from typing import Any, Dict, Mapping


SAMPLE_COLUMNS = (
    "t_s",
    "seq",
    "airTempC",
    "airRH",
    "solarRad_Wm2",
    "wind_mps",
    "vpd_kPa",
    "soilVWC",
    "leafTempC",
    "leafWetness",
)


def normalize_sample(sample: Mapping[str, Any]) -> Dict[str, float]:
    """Return the canonical numeric representation shared by controllers."""

    return {
        "t_s": float(sample["t_s"]),
        "seq": int(sample["seq"]),
        "airTempC": float(sample["airTempC"]),
        "airRH": float(sample["airRH"]),
        "solarRad_Wm2": float(sample["solarRad_Wm2"]),
        "wind_mps": float(sample["wind_mps"]),
        "vpd_kPa": float(sample["vpd_kPa"]),
        "soilVWC": float(sample["soilVWC"]),
        "leafTempC": float(sample["leafTempC"]),
        "leafWetness": float(sample["leafWetness"]),
    }
