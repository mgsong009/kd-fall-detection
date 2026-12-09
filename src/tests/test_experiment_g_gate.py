"""Focused checks for G's raw-axis rule and rejected-trial accounting."""

import unittest
from types import SimpleNamespace

import numpy as np

from preprocessing.window_gate import axis_statistics, pass_mask, whole_trial_scores


class OriginalView(SimpleNamespace):
    def __len__(self):
        return len(self.ids)


class GateTests(unittest.TestCase):
    def test_mixed_axis_statistics_and_strict_or(self):
        raw = np.zeros((2, 3, 6), dtype=np.float32)
        raw[0, :, 0] = [0, 2, 1]
        raw[0, :, 3] = [-3, 1, 0]
        raw[1, :, 1] = [1, 2, 3]
        dataset = SimpleNamespace(windows=raw)
        stats = axis_statistics(dataset, np.array([0, 1]), list(range(6)))
        np.testing.assert_array_equal(stats[0], [2, 0, 0, 3, 0, 0])
        self.assertEqual(pass_mask(stats, [2, 2, 2, 3, 0, 0]).tolist(), [False, False])
        self.assertEqual(pass_mask(stats, [2, 1, 2, 3, 0, 0]).tolist(), [False, True])

    def test_rejected_fall_trial_stays_in_denominator(self):
        original = OriginalView(
            ids=np.array(["a", "b", "c", "d"]),
            labels=np.array([0, 0, 1, 1]),
            trial_ids=np.array([0, 0, 1, 2]),
            trial_truth=np.array([0, 0, 1, 1]),
            class_order=["ADL", "FALL"],
            positive_class="FALL",
            part="validation",
        )
        predictions = SimpleNamespace(
            window_ids=np.array(["a", "c"]),
            probabilities=np.array([[0.9, 0.1], [0.1, 0.9]]),
            class_order=["ADL", "FALL"],
            part="validation",
        )
        scores = whole_trial_scores(
            original, np.array([True, False, True, False]), predictions, {"selected": 0.5}
        )["selected"]
        self.assertEqual(scores["trial_sens"], 0.5)
        self.assertEqual(scores["trial_spec"], 1.0)
        self.assertEqual(scores["win_sens"], 0.5)


if __name__ == "__main__":
    unittest.main()
