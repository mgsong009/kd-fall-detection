"""Independent R2 contracts; uses raw KFall and R2 preparation only."""

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_0 import _completed, make_plan
from models.base import PredictionCache, score_predictions, select_threshold
from preprocessing.kfall import WindowData, layout, load
from run import load_config


class IndependentR2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(R2 / "configs/experiment_0.json")
        cls.directory = (R2 / "configs" / cls.config["prepared_dir"]).resolve()
        cls.data = load(cls.directory, cls.config)

    def test_counts_and_labels(self):
        d = self.data
        ref = self.config["datasets"]["kfall"]["audit_reference"]
        trials = pd.read_csv(d.directory / "trials.csv")
        self.assertEqual(len(d.windows), ref["windows"])
        self.assertEqual(int(d.index["label"].sum()), ref["fall_windows"])
        self.assertEqual(len(trials), ref["trials"])
        self.assertEqual(int((trials.trial_class == "FALL").sum()), ref["fall_trials"])
        self.assertEqual(len(set(d.index["subject"])), ref["subjects"])
        self.assertEqual(d.windows.shape[1:], (50, 6))

    def test_splits_recomputed_with_sklearn(self):
        d = self.data
        y, groups = d.index["label"], d.index["subject"]
        evaluated = []
        for fold, (available, test) in enumerate(GroupKFold(5).split(y, y, groups)):
            tr, val = next(
                GroupShuffleSplit(
                    n_splits=1,
                    test_size=0.15,
                    random_state=self.config["reproducibility"]["base_seed"] + fold,
                ).split(available, y[available], groups[available])
            )
            split = d.splits["folds"][fold]
            for part, ids in [
                ("train", available[tr]),
                ("validation", available[val]),
                ("test", test),
            ]:
                self.assertEqual(sorted(set(groups[ids])), split["subjects"][part])
            evaluated.extend(split["subjects"]["test"])
        self.assertEqual(sorted(evaluated), sorted(set(groups)))

    def test_raw_windows_and_sample_mask(self):
        d = self.data
        spec = self.config["datasets"]["kfall"]
        trials = pd.read_csv(d.directory / "trials.csv")
        for kind in ["ADL", "FALL"]:
            for tid in trials.index[trials.trial_class == kind][:3]:
                row = trials.iloc[tid]
                frame = pd.read_csv(R2.parent / spec["sensor_path"] / row.relative_path)
                ids = np.flatnonzero(d.index["trial_index"] == tid)
                fc = frame[spec["columns"]["frame"]].to_numpy()
                if kind == "FALL":
                    onset = int(np.flatnonzero(fc == row.onset_frame)[0])
                    impact = int(np.flatnonzero(fc == row.impact_frame)[0])
                    stop = min(len(frame), impact + 51)
                else:
                    onset, stop = None, len(frame)
                self.assertEqual(len(ids), len(range(0, stop - 50 + 1, 10)))
                for i in ids:
                    start, end = int(d.index["start_row"][i]), int(d.index["end_row_exclusive"][i])
                    sample_truth = (
                        np.zeros(50, dtype=bool)
                        if onset is None
                        else np.arange(start, end) >= onset
                    )
                    self.assertEqual(int(d.index["label"][i]), int(sample_truth.sum() >= 20))
                for i in ids[:: max(1, len(ids) // 3)]:
                    start, end = int(d.index["start_row"][i]), int(d.index["end_row_exclusive"][i])
                    np.testing.assert_array_equal(
                        d.windows[i], frame[list(d.features)].to_numpy(dtype=np.float32)[start:end]
                    )

    def test_training_only_normalization(self):
        d = self.data
        norm = d.fit_normalization(0, d.features)
        training = set(d.splits["folds"][0]["subjects"]["train"])
        self.assertEqual(set(norm["training_subjects"]), training)
        count, sums, squares = 0, np.zeros(6), np.zeros(6)
        view = d.view(0, "train", d.features, norm)
        for batch in view.batches(512):
            self.assertTrue(set(batch["subject_id"]) <= training)
            flat = batch["x"].reshape(-1, 6).astype(np.float64)
            count += len(flat)
            sums += flat.sum(0)
            squares += (flat**2).sum(0)
        np.testing.assert_allclose(sums / count, 0, atol=1e-5)
        np.testing.assert_allclose(np.sqrt(squares / count - (sums / count) ** 2), 1, atol=1e-5)
        bad = copy.deepcopy(norm)
        bad["training_subjects"].append(d.splits["folds"][0]["subjects"]["test"][0])
        with self.assertRaises(ValueError):
            d.view(0, "train", d.features, bad)

    def test_boundaries(self):
        for covered in [19, 20, 21]:
            self.assertEqual(bool(layout(50, 50 - covered, 49)[2][0]), covered >= 20)
        self.assertEqual(len(layout(49, None, None)[0]), 0)
        self.assertEqual(layout(200, 80, 99)[3], 150)
        self.assertFalse(layout(100, None, None)[2].any())

    def test_plan_and_smoke_excludes_test(self):
        d = self.data
        plan = make_plan(self.config, d.folds)
        self.assertEqual(len(plan), 20)
        self.assertEqual(sum(j["role"] == "student" for j in plan), 10)
        for fold in d.folds:
            jobs = [j for j in plan if j["fold"] == fold and j["role"] == "student"]
            self.assertEqual(jobs[0]["initial_job"], jobs[1]["initial_job"])
            norm = d.fit_normalization(fold, d.features)
            test_subjects = set(d.splits["folds"][fold]["subjects"]["test"])
            for part in ["train", "validation"]:
                view = d.view(fold, part, d.features, norm, count=512, balanced_only=True)
                self.assertFalse(set(d.index["subject"][view.indices]) & test_subjects)
        with self.assertRaises(ValueError):
            d.view(0, "test", d.features, d.fit_normalization(0, d.features), count=512)

    def test_metrics_expected_values_and_selection_guard(self):
        p = np.array([0.1, 0.8, 0.6, 0.7])
        cache = PredictionCache(
            np.array(["a", "b", "c", "d"]),
            np.column_stack([1 - p, p]),
            ["ADL", "FALL"],
            "fixture",
            "fixture",
            0,
            "validation",
            None,
            "fixture",
            ["fixture"],
            "fixture",
            {"source": "fixture"},
            "FALL",
            np.array([0, 0, 1, 1]),
            np.array([0, 0, 1, 1]),
            np.array([0, 0, 1, 1]),
        )
        score = score_predictions(cache, {"fixed": 0.5}, "FALL")["fixed"]
        self.assertEqual(score["trial_sens"], 1)
        self.assertEqual(score["trial_spec"], 0)
        self.assertEqual(score["win_spec"], 0.5)
        self.assertEqual(select_threshold(cache, self.config["evaluation"]).threshold, 0.5)
        cache.part = "test"
        with self.assertRaises(ValueError):
            select_threshold(cache, self.config["evaluation"])

    def test_no_external_project_imports_or_paths(self):
        import ast

        for folder in ["preprocessing", "models", "experiments", "tests"]:
            for path in (R2 / folder).glob("*.py"):
                source = path.read_text(encoding="utf-8-sig")
                ast.parse(source)
                self.assertNotIn("ROOT / " + "'code'", source)
                self.assertNotIn("/".join(["outputs", "stage"]), source)
                self.assertNotIn("/".join(["configs", "experiment_A.json"]), source)
        for module in list(sys.modules.values()):
            filename = getattr(module, "__file__", None)
            if filename:
                self.assertFalse(Path(filename).resolve().is_relative_to(R2.parent / "code"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
