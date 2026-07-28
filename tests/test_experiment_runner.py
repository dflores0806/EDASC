import unittest

from edasc.controllers.edasc import EDASCController
from edasc.controllers.periodic import PeriodicSamplingController
from edasc.controllers.rule_based import RuleBasedController
from experiments.run_experiments import (
    build_experiment_controller,
    sensitivity_settings,
)


class ExperimentRunnerTest(unittest.TestCase):
    def test_factory_builds_independent_controller_variants(self) -> None:
        self.assertIsInstance(
            build_experiment_controller("periodic"),
            PeriodicSamplingController,
        )
        self.assertIsInstance(
            build_experiment_controller("rules-only"),
            RuleBasedController,
        )
        anomaly_only = build_experiment_controller("anomaly-only")
        self.assertIsInstance(anomaly_only, EDASCController)
        self.assertFalse(anomaly_only.enable_rules)
        self.assertTrue(anomaly_only.enable_anomaly)
        self.assertFalse(anomaly_only.enable_drift)

    def test_sensitivity_is_one_factor_at_a_time(self) -> None:
        settings = sensitivity_settings()
        self.assertEqual(len(settings), 9)
        self.assertEqual(settings[0][0], "default")
        self.assertEqual(
            {setting[1] for setting in settings[1:]},
            {
                "reference_window",
                "warning_score",
                "warning_persistence",
                "cooldown_s",
            },
        )


if __name__ == "__main__":
    unittest.main()
