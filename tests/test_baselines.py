import unittest
from pathlib import Path

from edasc.controllers.fixed import FixedL2Controller
from edasc.controllers.periodic import PeriodicSamplingController
from experiments.replay import load_trace, run_replay, summarize
from experiments.run_baselines import run_controller
from experiments.scenarios import generate_scenario


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data" / "legacy" / "vineyard_trace.csv"


class TrafficBaselinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = load_trace(TRACE)

    def test_fixed_l2_emits_every_sample(self) -> None:
        log = run_controller(self.frame, FixedL2Controller())
        summary = summarize(log)
        self.assertEqual(summary["samples"], 3600)
        self.assertEqual(summary["sent_msgs"], 3600)
        self.assertEqual(summary["mode_counts"], {"L2": 3600})
        self.assertEqual(summary["mode_transitions"], 0)

    def test_periodic_five_seconds_emits_720_samples(self) -> None:
        log = run_controller(
            self.frame,
            PeriodicSamplingController(period_s=5.0),
        )
        summary = summarize(log)
        self.assertEqual(summary["sent_msgs"], 720)
        self.assertEqual(log.loc[log["emitted"] == 1, "t_s"].iloc[:3].tolist(), [
            0.0,
            5.0,
            10.0,
        ])

    def test_fixed_l2_is_traffic_upper_bound_for_rule_based_control(self) -> None:
        fixed = summarize(run_controller(self.frame, FixedL2Controller()))
        static = summarize(run_replay(self.frame))
        self.assertGreater(
            fixed["total_bytes_sent"],
            static["total_bytes_sent"],
        )

    def test_periodic_rejects_invalid_interval(self) -> None:
        with self.assertRaises(ValueError):
            PeriodicSamplingController(period_s=0)

    def test_generated_labels_are_preserved_in_baseline_log(self) -> None:
        scenario, _ = generate_scenario(self.frame, "S1", seed=42)
        log = run_controller(scenario, FixedL2Controller())
        self.assertIn("ground_truth", log.columns)
        self.assertEqual(
            int((log["ground_truth"] != "NORMAL").sum()),
            195,
        )


if __name__ == "__main__":
    unittest.main()
