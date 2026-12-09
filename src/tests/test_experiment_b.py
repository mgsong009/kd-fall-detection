"""B contract tests: channel isolation, pairing, alignment, and failure guards."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_b import make_plan, validate_config
from models import build_model
from models.base import PredictionCache, _check_fit_data, select_threshold
from preprocessing.kfall import _orientation_features, load
from run import configure_runtime, load_config


class ExperimentB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(R2 / "configs/experiment_b.json")
        configure_runtime(cls.config)

    def test_plan_and_dependencies(self):
        jobs = make_plan(self.config, list(range(5)))
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len({j["job_id"] for j in jobs}), 30)
        self.assertEqual(sum(j["action"] == "train" for j in jobs), 25)
        for fold in range(5):
            students = [j for j in jobs if j["fold"] == fold and j["role"] == "student"]
            self.assertEqual(len(students), 3)
            self.assertEqual(len({j["initial_job"] for j in students}), 1)
            self.assertTrue(all(j["features"] == "six_axis" for j in students))
        for bad in [[], [0, 0], [5], [-1], [True]]:
            with self.assertRaises(ValueError):
                make_plan(self.config, bad)

    def test_protocol_changes_fail(self):
        for edit in ["student", "orientation", "training", "teacher"]:
            c = copy.deepcopy(self.config)
            if edit == "student":
                c["experiments"]["definitions"]["B"]["features"] = "nine_channel"
            elif edit == "orientation":
                c["datasets"]["kfall"]["orientation"]["angle_unit"] = "radians"
            elif edit == "training":
                c["training"]["distillation"]["temperature"] = 3
            else:
                c["models"]["cnn4_9ch"]["filters"] = 64
            with self.assertRaises(ValueError):
                validate_config(c)

    def test_orientation_formula_and_failure(self):
        spec = self.config["datasets"]["kfall"]
        x = pd.DataFrame(
            {"EulerX": [0, 90, -90, 180, -180, 179.9, -179.9], "EulerY": [0, 90, -90, 0, 0, 0, 0]}
        )
        f = _orientation_features(x, spec)
        np.testing.assert_allclose(f["roll_sin"][:5], [0, 1, -1, 0, 0], atol=1e-14)
        np.testing.assert_allclose(f["roll_cos"][:5], [1, 0, 0, -1, -1], atol=1e-14)
        np.testing.assert_allclose(f["pitch_scaled"][:3], [0, 1, -1], atol=0)
        np.testing.assert_allclose(f["roll_sin"] ** 2 + f["roll_cos"] ** 2, 1, atol=1e-14)
        self.assertLess(abs(f["roll_sin"][-1] - f["roll_sin"][-2]), 0.004)
        x.loc[0, "EulerX"] = np.nan
        with self.assertRaises(ValueError):
            _orientation_features(x, spec)

    def test_model_shape_and_parameter_counts(self):
        import keras

        for name, ch, count in [
            ("cnn4_6ch", 6, 152578),
            ("cnn4_9ch", 9, 153730),
            ("tinycnn_f8", 6, 546),
        ]:
            m = build_model(name, self.config, (50, ch), 42)
            self.assertEqual(m.count_params(), count)
            self.assertEqual(m.output_shape[-1], 2)
            y = m(np.zeros((2, 50, ch), np.float32), training=False).numpy()
            np.testing.assert_allclose(y.sum(axis=1), 1, atol=1e-6)
            keras.backend.clear_session()

    def test_cache_alignment_and_wrong_part_rejection(self):
        d = load((R2 / "configs" / self.config["prepared_dir"]).resolve(), self.config)

        def view(part, channels):
            return d.view(
                0, part, channels, d.fit_normalization(0, channels), count=64, balanced_only=True
            )

        six = d.features[:6]
        train = view("train", six)
        val = view("validation", six)
        teacher = view("train", d.features)
        np.testing.assert_array_equal(train.ids, teacher.ids)
        self.assertNotEqual(train.normalization_id, teacher.normalization_id)

        def cache(v):
            p = np.column_stack(
                [np.linspace(0.1, 0.9, len(v)), np.linspace(0.9, 0.1, len(v))]
            ).astype(np.float32)
            return PredictionCache(
                v.ids,
                p,
                class_order=list(v.class_order),
                dataset_id=v.dataset_id,
                split_id=v.split_id,
                fold=v.fold,
                part=v.part,
                subset=v.subset,
                model_id="fixed_teacher",
                features=list(v.features),
                normalization_id=v.normalization_id,
                normalization_source=v.normalization_source,
                positive_class=v.positive_class,
                labels=v.labels,
                trial_ids=v.trial_ids,
                trial_truth=v.trial_truth,
            )

        t = cache(teacher)
        v = cache(view("validation", d.features))
        order = np.random.default_rng(42).permutation(len(train))
        np.testing.assert_array_equal(t.rows(train.ids[order]), t.probabilities[order])
        m = build_model("tinycnn_f8", self.config, (50, 6), 42)
        _check_fit_data(m, train, val, {"train": t, "validation": v})
        t.part = "validation"
        with self.assertRaises(ValueError):
            _check_fit_data(m, train, val, {"train": t, "validation": v})
        v.part = "test"
        with self.assertRaises(ValueError):
            select_threshold(v, self.config["evaluation"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
