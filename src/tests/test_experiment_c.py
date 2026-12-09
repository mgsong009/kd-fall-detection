"""C-specific boundary, sampling, normalization and restart-integrity checks."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_0 import _mark
from experiments.experiment_c import Progress, completed, make_plan, selections
from preprocessing.kfall import layout, load
from preprocessing.sisfall import (
    FEATURES,
    SisFallDataset,
    aligned_bounds,
    converted_sensor,
    read_sensor,
    select_trials,
)


class CTests(unittest.TestCase):
    def test_temporal_mapping_and_intersection_boundary(self):
        labels = np.zeros(120)
        labels[3:42] = 2
        self.assertEqual(aligned_bounds(labels), (2, 20))
        self.assertEqual(aligned_bounds(labels[0:42]), (2, 20))
        for overlap in [19, 20, 21]:
            _, _, y, _ = layout(50, 50 - overlap, 49)
            self.assertEqual(bool(y[0]), overlap >= 20)
        _, _, _, stop = layout(500, 10, 30)
        self.assertEqual(stop, 81)
        labels[60] = 2
        with self.assertRaises(ValueError):
            aligned_bounds(labels)

    def test_sensor_units_channels_and_trailing_whitespace(self):
        x = np.tile([256, 0, -256, 16384, 0, -16384, 9999, 9999, 9999], (200, 1))
        y = converted_sensor(x)
        self.assertEqual(y.shape, (100, 6))
        np.testing.assert_allclose(
            y[30:60], np.tile([1, 0, -1, 1000, 0, -1000], (30, 1)), atol=1e-10
        )
        with tempfile.TemporaryDirectory(dir=R2 / "results/.runtime_temp") as directory:
            path = Path(directory) / "sensor.txt"
            path.write_text("1,2,3,4,5,6,7,8,9;\n  ", encoding="utf-8")
            np.testing.assert_array_equal(read_sensor(path), [[1, 2, 3, 4, 5, 6, 7, 8, 9]])

    def test_nested_training_subjects_and_two_normalization_sources(self):
        kfall = load(R2 / "results/preprocessing/kfall_current")
        config = json.loads((R2 / "configs/experiment_c.json").read_text(encoding="utf-8"))
        sisfall = SisFallDataset(R2.parent / config["sisfall"]["prepared_dir"])
        for fold in kfall.folds:
            selected = selections(kfall, fold, 42)
            self.assertEqual(selected, selections(kfall, fold, 42))
            previous = set()
            split = kfall.splits["folds"][fold]["subjects"]
            for n in ["1", "2", "4", "8", "all"]:
                chosen = set(selected[n])
                self.assertTrue(previous <= chosen)
                self.assertFalse(chosen & set(split["validation"] + split["test"]))
                self.assertEqual(len(chosen), len(split["train"]) if n == "all" else int(n))
                previous = chosen
        subjects = selections(kfall, 0, 42)["1"]
        student_stats = kfall.fit_normalization(0, FEATURES, subjects=subjects)
        teacher_stats = sisfall.fit_normalization(0, FEATURES)
        student = kfall.view(
            0, "train", FEATURES, student_stats, subjects=subjects, count=32, balanced_only=True
        )
        teacher = kfall.view(
            0, "train", FEATURES, teacher_stats, subjects=subjects, count=32, balanced_only=True
        )
        np.testing.assert_array_equal(student.ids, teacher.ids)
        self.assertNotEqual(student.normalization_id, teacher.normalization_id)
        a, b = next(student.batches(16)), next(teacher.batches(16))
        self.assertFalse(np.allclose(a["x"], b["x"]))
        with self.assertRaises(ValueError):
            kfall.fit_normalization(
                0, FEATURES, subjects=kfall.splits["folds"][0]["subjects"]["test"]
            )

    def test_plan_and_completed_file_tamper_rejected(self):
        plan = make_plan([0, 1, 2, 3, 4])
        self.assertEqual(len(plan), 56)
        self.assertEqual(sum(j["role"] == "student" for j in plan), 50)
        with tempfile.TemporaryDirectory(dir=R2 / "results/.runtime_temp") as directory:
            out = Path(directory)
            (out / "completed").mkdir()
            folder = out / "initial"
            folder.mkdir()
            (folder / "initial.weights.h5").write_bytes(b"initial")
            job = next(j for j in plan if j["role"] == "initial")
            _mark(out, job, folder, {})
            self.assertIsNotNone(completed(out, job))
            (folder / "initial.weights.h5").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                completed(out, job)

    def test_exclusions_are_exact_relative_paths(self):
        with tempfile.TemporaryDirectory(dir=R2 / "results/.runtime_temp") as directory:
            root = Path(directory)
            excluded = [f"SA15/D17_SE15_R0{i}.txt" for i in range(1, 6)]
            for subject in ["SA15", "SE15"]:
                (root / subject).mkdir()
                for i in range(1, 6):
                    (root / subject / f"D17_SE15_R0{i}.txt").write_text("sensor", encoding="utf-8")
            selected, omitted = select_trials(root, excluded)
            self.assertEqual(len(omitted), 5)
            self.assertEqual(
                {p.relative_to(root).as_posix() for p in selected},
                {f"SE15/D17_SE15_R0{i}.txt" for i in range(1, 6)},
            )
            with self.assertRaises(ValueError):
                select_trials(root, ["SA15/nonexistent.txt"])

    def test_progress_counts_and_reuse_display(self):
        with tempfile.TemporaryDirectory(dir=R2 / "results/.runtime_temp") as directory:
            out = Path(directory)
            (out / "completed").mkdir()
            plan = make_plan([0, 1, 2, 3, 4])
            reuse = {
                "initial": {str(i): True for i in range(5)},
                "alone": {str(i): True for i in range(5)},
            }
            progress = Progress(out, plan, False, reuse)
            progress.job(plan[0])
            state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual(state["planned_jobs"], 56)
            self.assertEqual(state["planned_students"], 50)
            self.assertEqual(sum(j["action"] == "reuse" for j in state["jobs"]), 10)
            self.assertEqual(state["completed_folds"], 0)
            self.assertTrue(state["updated_at"])
            self.assertEqual(state["run_id"], out.name)
            for i, job in enumerate(j for j in plan if j["role"] == "student" and j["fold"] == 0):
                (out / "completed" / f"probe{i}.json").write_text(
                    json.dumps({"job": job}), encoding="utf-8"
                )
            progress.update({"phase": "probe"})
            state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual(state["completed_students"], 10)
            self.assertEqual(state["completed_folds"], 1)


if __name__ == "__main__":
    unittest.main()
