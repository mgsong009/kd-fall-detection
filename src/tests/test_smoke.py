"""Smoke tests that run without the KFall/SisFall data.

Run from src/:  python -m unittest tests.test_smoke  (or: python src/tests/test_smoke.py)
"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))

from models import build_model
from models.base import _compute_loss, _make_hard_loss, _metrics, _select_threshold

CONFIGS = R2 / "configs"
WINDOW = 50


def load_config(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8-sig"))


class ModelSmokeTest(unittest.TestCase):
    """Every architecture builds, matches its audited size and outputs probabilities."""

    def check(self, config, name, channels, parameters):
        model = build_model(name, config, (WINDOW, channels), seed=0)
        self.assertEqual(model.count_params(), parameters)
        x = np.random.default_rng(0).normal(size=(4, WINDOW, channels)).astype(np.float32)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (4, 2))
        np.testing.assert_allclose(y.sum(axis=1), 1.0, rtol=1e-5)

    def test_students_match_paper_sizes(self):
        config = load_config("experiment_a.json")
        for name, parameters in {
            "tinycnn_f8": 546,
            "tinycnn_f4": 178,
            "tinycnn_f2": 66,
            "tinycnn_f1": 28,
        }.items():
            with self.subTest(name):
                self.check(config, name, 6, parameters)

    def test_cnn_teachers(self):
        self.check(load_config("experiment_a.json"), "cnn4", 6, 152578)
        self.check(load_config("experiment_a.json"), "cnn8", 6, 89858)
        config = load_config("experiment_b.json")
        self.check(config, "cnn4_6ch", 6, 152578)
        self.check(config, "cnn4_9ch", 9, 153730)

    def test_sequence_teachers(self):
        config = load_config("experiment_f.json")
        for name, channels, parameters in [
            ("lstm_6ch", 6, 10658),
            ("lstm_9ch", 9, 11234),
            ("transformer_6ch", 6, 9218),
            ("transformer_9ch", 9, 9506),
        ]:
            with self.subTest(name):
                self.check(config, name, channels, parameters)


class DistillationLossTest(unittest.TestCase):
    """The distillation loss mixes focal loss with a T^2-scaled KL term."""

    def setUp(self):
        self.training = load_config("experiment_0.json")["training"]
        self.hard_loss = _make_hard_loss(self.training)
        self.y = np.array([[1, 0], [0, 1]], dtype=np.float32)
        self.student = np.array([[0.8, 0.2], [0.3, 0.7]], dtype=np.float32)

    def test_without_teacher_is_hard_loss(self):
        total, hard, soft = _compute_loss(self.y, self.student, self.hard_loss, self.training)
        self.assertAlmostEqual(float(total), float(hard), places=6)
        self.assertEqual(float(soft), 0.0)

    def test_matching_teacher_adds_no_soft_loss(self):
        total, hard, soft = _compute_loss(
            self.y, self.student, self.hard_loss, self.training, teacher=self.student
        )
        alpha = self.training["distillation"]["alpha_soft_weight"]
        self.assertAlmostEqual(float(soft), 0.0, places=6)
        self.assertAlmostEqual(float(total), (1 - alpha) * float(hard), places=6)

    def test_disagreeing_teacher_adds_soft_loss(self):
        teacher = self.student[:, ::-1].copy()
        _, _, soft = _compute_loss(
            self.y, self.student, self.hard_loss, self.training, teacher=teacher
        )
        self.assertGreater(float(soft), 0.0)


class EvaluationTest(unittest.TestCase):
    """Trial scores use the maximum window probability; thresholds come from validation."""

    # Two fall trials (1, 2) and two ADL trials (3, 4), three windows each.
    trial_ids = np.repeat([1, 2, 3, 4], 3)
    trial_truth = np.repeat([1, 1, 0, 0], 3)
    window_truth = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    probabilities = np.array([0.1, 0.9, 0.2, 0.1, 0.6, 0.1, 0.3, 0.4, 0.2, 0.1, 0.7, 0.1])

    def test_trial_metrics(self):
        metrics = _metrics(
            self.probabilities, self.window_truth, self.trial_ids, self.trial_truth, 0.5, 1
        )
        # Trials: both falls exceed 0.5, ADL trial 4 peaks at 0.7 (false alarm).
        self.assertEqual(metrics["trial_sens"], 1.0)
        self.assertEqual(metrics["trial_spec"], 0.5)
        self.assertAlmostEqual(metrics["trial_gmean"], math.sqrt(0.5))
        self.assertEqual(metrics["win_sens"], 1.0)

    def test_threshold_selection_prefers_best_gmean(self):
        threshold, table = _select_threshold(
            self.probabilities,
            self.trial_ids,
            self.trial_truth,
            [0.3, 0.5, 0.65, 0.8],
            1,
            source="validation",
        )
        # 0.5 and 0.8 tie at G-mean sqrt(0.5); the lower threshold wins.
        self.assertEqual(threshold, 0.5)
        self.assertEqual(len(table), 4)

    def test_threshold_selection_rejects_test_data(self):
        with self.assertRaises(ValueError):
            _select_threshold(
                self.probabilities, self.trial_ids, self.trial_truth, [0.5], 1, source="test"
            )


if __name__ == "__main__":
    unittest.main()
