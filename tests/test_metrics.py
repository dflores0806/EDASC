import unittest

import pandas as pd

from experiments.metrics import (
    add_fixed_l2_reductions,
    compute_run_metrics,
)


class EvaluationMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.log = pd.DataFrame(
            {
                "t_s": [0, 1, 2, 3, 4, 5],
                "mode": ["L0", "L0", "L1", "L1", "L2", "L0"],
                "event": [
                    "NORMAL",
                    "NORMAL",
                    "WARNING",
                    "WARNING",
                    "CRITICAL",
                    "NORMAL",
                ],
                "emitted": [0, 0, 1, 1, 1, 0],
                "bytes_sent": [0, 0, 100, 100, 200, 0],
                "episode_id": ["NONE", "E1", "E1", "NONE", "E2", "NONE"],
                "severity": ["NONE", "WARNING", "WARNING", "NONE", "CRITICAL", "NONE"],
                "processing_time_ns": [1000, 2000, 3000, 4000, 5000, 6000],
            }
        )

    def test_detection_and_episode_metrics_are_separate(self) -> None:
        metrics = compute_run_metrics(
            self.log,
            controller="edasc",
            scenario="S2",
            seed=7,
        )
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertEqual(metrics["episode_detection_rate"], 1.0)
        self.assertEqual(metrics["episode_target_reach_rate"], 1.0)
        self.assertEqual(metrics["alert_delay_p50_s"], 0.5)
        self.assertEqual(metrics["mode_transitions"], 3)

    def test_acquisition_policy_has_no_detection_scores(self) -> None:
        metrics = compute_run_metrics(
            self.log,
            controller="periodic",
            scenario="S2",
            seed=7,
        )
        self.assertFalse(metrics["detection_applicable"])
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["episode_detection_rate"])
        self.assertEqual(metrics["episode_observation_rate"], 1.0)

    def test_drift_uses_episode_metrics_not_sample_recall(self) -> None:
        metrics = compute_run_metrics(
            self.log,
            controller="edasc",
            scenario="S3",
            seed=7,
        )
        self.assertTrue(metrics["detection_applicable"])
        self.assertFalse(metrics["sample_detection_applicable"])
        self.assertIsNone(metrics["recall"])
        self.assertEqual(metrics["episode_detection_rate"], 1.0)

    def test_fixed_l2_reduction_is_paired_by_trace(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "controller": "fixed-l2",
                    "scenario": "S1",
                    "seed": 1,
                    "total_bytes_sent": 1000,
                    "sent_msgs": 100,
                },
                {
                    "controller": "edasc",
                    "scenario": "S1",
                    "seed": 1,
                    "total_bytes_sent": 250,
                    "sent_msgs": 20,
                },
            ]
        )
        result = add_fixed_l2_reductions(frame)
        edasc = result.loc[result["controller"].eq("edasc")].iloc[0]
        self.assertEqual(edasc["traffic_reduction_vs_fixed_pct"], 75.0)
        self.assertEqual(edasc["message_reduction_vs_fixed_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()
