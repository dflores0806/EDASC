import unittest
from pathlib import Path

from edasc.controllers.adaptive import AdaptiveStatisticalController
from edasc.controllers.edasc import EDASCController
from experiments.replay import load_trace
from experiments.run_baselines import run_controller
from experiments.scenarios import generate_scenario


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data" / "legacy" / "vineyard_trace.csv"


class EDASCControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = load_trace(TRACE)

    def run_scenario(self, scenario: str, controller=None):
        frame, episodes = generate_scenario(self.source, scenario, seed=42)
        log = run_controller(
            frame,
            controller or AdaptiveStatisticalController(),
        )
        return log, episodes

    def test_nominal_scenario_has_no_drift_and_few_alerts(self) -> None:
        log, _ = self.run_scenario("S0")
        alerts = log["event"].isin(("WARNING", "CRITICAL"))
        self.assertFalse(log["drift_detected"].any())
        self.assertLessEqual(int(alerts.sum()), 10)

    def test_both_multivariate_episodes_are_detected(self) -> None:
        log, _ = self.run_scenario("S2")
        alerts = log["event"].isin(("WARNING", "CRITICAL"))
        detected = set(log.loc[alerts, "episode_id"]) - {"NONE"}
        self.assertEqual(detected, {"S2-E1", "S2-E2"})
        self.assertIn("L2", set(log["mode"]))
        self.assertFalse(log["drift_detected"].any())

    def test_abrupt_and_gradual_drift_are_confirmed_in_labelled_window(self) -> None:
        for scenario in ("S3", "S4"):
            with self.subTest(scenario=scenario):
                log, episodes = self.run_scenario(scenario)
                detections = log.index[log["drift_detected"]].tolist()
                self.assertEqual(len(detections), 1)
                self.assertGreaterEqual(detections[0], episodes[0].start_idx)
                self.assertLess(detections[0], episodes[0].end_idx)

    def test_hybrid_controller_retains_static_rule_coverage(self) -> None:
        log, _ = self.run_scenario("S1", EDASCController())
        alerts = log["event"].isin(("WARNING", "CRITICAL"))
        detected = set(log.loc[alerts, "episode_id"]) - {"NONE"}
        self.assertEqual(detected, {"S1-E1", "S1-E2", "S1-E3"})
        self.assertTrue(
            log.loc[log["episode_id"] == "S1-E1", "decision_source"]
            .str.contains("rules")
            .any()
        )

    def test_common_log_contains_adaptive_diagnostics(self) -> None:
        log, _ = self.run_scenario("S2")
        expected = {
            "anomaly_score",
            "rule_severity",
            "drift_detected",
            "recalibrating",
            "processing_time_ns",
        }
        self.assertTrue(expected.issubset(log.columns))
        self.assertTrue((log["processing_time_ns"] > 0).all())


if __name__ == "__main__":
    unittest.main()
