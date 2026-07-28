import unittest

from edasc.config import EDASCConfig
from edasc.controllers.rule_based import detect_event, policy
from edasc.state import EDASCState


class RuleBasedControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EDASCConfig()
        self.features = {
            "soilVWC_min": 0.25,
            "vpd_max": 0.50,
            "soilVWC_slope": 0.0,
            "vpd_slope": 0.0,
        }

    def test_normal_event(self) -> None:
        self.assertEqual(detect_event(self.features, self.config), "NORMAL")

    def test_warning_event(self) -> None:
        features = dict(self.features, soilVWC_min=0.18)
        self.assertEqual(detect_event(features, self.config), "WARNING")

    def test_critical_event_has_priority(self) -> None:
        features = dict(self.features, vpd_max=1.0)
        self.assertEqual(detect_event(features, self.config), "CRITICAL")

    def test_critical_event_opens_l2_burst(self) -> None:
        state = EDASCState()
        mode = policy("CRITICAL", 10.0, state, self.config)
        self.assertEqual(mode, "L2")
        self.assertEqual(state.burst_until_t, 130.0)

        mode = policy("NORMAL", 20.0, state, self.config)
        self.assertEqual(mode, "L2")

        mode = policy("NORMAL", 130.0, state, self.config)
        self.assertEqual(mode, "L0")


if __name__ == "__main__":
    unittest.main()
