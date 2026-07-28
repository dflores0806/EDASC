import tempfile
import unittest
from pathlib import Path

import pandas as pd

from edasc.controllers.rule_based import RuleBasedController
from experiments.replay import load_trace
from experiments.run_baselines import run_controller
from experiments.scenarios import generate_scenario, generate_suite


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data" / "legacy" / "vineyard_trace.csv"


class ScenarioGenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = load_trace(TRACE)

    def test_nominal_trace_is_safe_for_static_rules(self) -> None:
        frame, episodes = generate_scenario(self.source, "S0", seed=42)
        log = run_controller(frame, RuleBasedController())
        self.assertEqual(episodes, [])
        self.assertEqual(set(frame["ground_truth"]), {"NORMAL"})
        self.assertEqual(
            set(log.loc[log["event"] != "WARMUP", "event"]),
            {"NORMAL"},
        )
        self.assertTrue(frame["vpd_kPa"].between(0.30, 0.50).all())
        self.assertTrue(frame["soilVWC"].between(0.25, 0.268).all())

    def test_threshold_events_have_independent_labels(self) -> None:
        frame, episodes = generate_scenario(self.source, "S1", seed=42)
        self.assertEqual(len(episodes), 3)
        self.assertEqual(
            set(frame.loc[frame["ground_truth"] != "NORMAL", "episode_id"]),
            {"S1-E1", "S1-E2", "S1-E3"},
        )
        self.assertIn("legacy_event", frame.columns)
        self.assertNotIn("event", frame.columns)

    def test_multivariate_anomalies_do_not_cross_rule_values(self) -> None:
        frame, episodes = generate_scenario(self.source, "S2", seed=42)
        self.assertEqual(len(episodes), 2)
        self.assertLess(float(frame["vpd_kPa"].max()), 0.65)
        self.assertGreater(float(frame["soilVWC"].min()), 0.20)

    def test_abrupt_drift_persists_beyond_labelled_onset(self) -> None:
        frame, episodes = generate_scenario(self.source, "S3", seed=42)
        episode = episodes[0]
        self.assertEqual(episode.end_idx - episode.start_idx, 180)
        self.assertEqual(
            set(frame.iloc[episode.start_idx:]["drift_type"]),
            {"abrupt"},
        )
        self.assertEqual(
            set(frame.iloc[episode.end_idx:]["ground_truth"]),
            {"NORMAL"},
        )
        self.assertEqual(
            set(frame.iloc[episode.end_idx:]["regime"]),
            {"post_drift"},
        )

    def test_generation_is_reproducible(self) -> None:
        first, _ = generate_scenario(self.source, "S2", seed=7)
        second, _ = generate_scenario(self.source, "S2", seed=7)
        pd.testing.assert_frame_equal(first, second)

    def test_suite_writes_five_scenarios_per_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = generate_suite(self.source, Path(tmp), seeds=[7, 11])
            self.assertEqual(len(manifest["scenarios"]), 10)
            self.assertTrue((Path(tmp) / "manifest.json").exists())
            self.assertTrue(
                (Path(tmp) / "seed_7" / "S0_nominal.csv").exists()
            )


if __name__ == "__main__":
    unittest.main()
