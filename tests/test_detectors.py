import unittest
from dataclasses import replace

from edasc.config import AdaptiveConfig
from edasc.detectors import PageHinkley, RollingMultivariateDetector


def sample(seq: int, *, canopy_offset: float = 0.0):
    return {
        "t_s": float(seq),
        "seq": seq,
        "airTempC": 24.0,
        "airRH": 60.0,
        "solarRad_Wm2": 500.0,
        "wind_mps": 2.5,
        "vpd_kPa": 0.4,
        "soilVWC": 0.25,
        "leafTempC": 24.8 + canopy_offset,
        "leafWetness": 0.02,
    }


class StatisticalDetectorTest(unittest.TestCase):
    def test_page_hinkley_detects_a_step_change(self) -> None:
        detector = PageHinkley(delta=0.01, threshold=5.0, min_samples=10)
        detections = [
            detector.update(value)
            for value in ([0.0] * 50 + [1.0] * 50)
        ]
        self.assertTrue(any(detections[50:]))

    def test_anomaly_detector_has_explicit_warmup(self) -> None:
        config = replace(
            AdaptiveConfig(),
            reference_window=10,
            warmup_samples=5,
        )
        detector = RollingMultivariateDetector(config)
        results = [detector.step(sample(index)) for index in range(6)]
        self.assertEqual([item.severity for item in results[:5]], ["WARMUP"] * 5)
        self.assertEqual(results[5].severity, "NORMAL")

    def test_persistent_relation_change_is_detected(self) -> None:
        config = replace(
            AdaptiveConfig(),
            reference_window=20,
            warmup_samples=10,
            warning_persistence=3,
        )
        detector = RollingMultivariateDetector(config)
        for index in range(20):
            detector.step(sample(index))
        results = [
            detector.step(sample(20 + index, canopy_offset=3.0))
            for index in range(8)
        ]
        self.assertIn("WARNING", [item.severity for item in results])

    def test_invalid_reference_configuration_is_rejected(self) -> None:
        config = replace(
            AdaptiveConfig(),
            reference_window=5,
            warmup_samples=10,
        )
        with self.assertRaises(ValueError):
            RollingMultivariateDetector(config)


if __name__ == "__main__":
    unittest.main()
