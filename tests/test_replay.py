import hashlib
import unittest
from pathlib import Path

from experiments.replay import load_trace, run_replay, summarize


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "data" / "legacy" / "vineyard_trace.csv"


class OfflineReplayTest(unittest.TestCase):
    def test_frozen_trace_hash(self) -> None:
        digest = hashlib.sha256(TRACE.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "cac6c5f68685f730f564c6f5ea92ad6220aff8fbc6110d3315668b023ca6e01d",
        )

    def test_default_baseline_regression(self) -> None:
        log = run_replay(load_trace(TRACE))
        self.assertEqual(
            summarize(log),
            {
                "samples": 3600,
                "sent_msgs": 3581,
                "total_bytes_sent": 2799576,
                "total_bytes_calc": 2803084,
                "mode_counts": {"L2": 3518, "L1": 58, "L0": 24},
                "event_counts": {
                    "CRITICAL": 3518,
                    "WARNING": 58,
                    "NORMAL": 20,
                    "WARMUP": 4,
                },
                "bytes_by_mode": {
                    "L0": 2427,
                    "L1": 44500,
                    "L2": 2752649,
                },
                "mode_transitions": 4,
            },
        )

    def test_replay_is_deterministic(self) -> None:
        frame = load_trace(TRACE)
        first = run_replay(frame)
        second = run_replay(frame)
        self.assertTrue(first.equals(second))


if __name__ == "__main__":
    unittest.main()
