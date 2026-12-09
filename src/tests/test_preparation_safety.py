"""Exercise preparation reuse, failure, and tamper guards on local synthetic files."""

import copy
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from preprocessing.kfall import file_hash, load, prepare
from run import load_config


class PreparationSafety(unittest.TestCase):
    def test_reuse_tampering_and_failed_publication(self):
        # This disposable root stays within the R2 workspace; real inputs are never edited.
        base = R2 / "results/verification"
        base.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=base, prefix="preparation_fixture_") as temporary:
            root = Path(temporary).resolve()
            self.assertTrue(root.is_relative_to(R2.resolve()))
            config = copy.deepcopy(load_config(R2 / "configs/experiment_0.json"))
            spec = config["datasets"]["kfall"]
            sensor = root / spec["sensor_path"]
            labels = root / spec["label_path"]
            labels.mkdir(parents=True)
            for sid in range(1, 11):
                subject = f"SA{sid:02d}"
                folder = sensor / subject
                folder.mkdir(parents=True)
                for task in [1, 20]:
                    times = np.arange(150) / 100
                    frame = {"TimeStamp(s)": times, "FrameCounter": np.arange(1, 151)}
                    for i, name in enumerate(spec["feature_sets"]["six_axis"]):
                        frame[name] = times + sid + i + task / 100
                    pd.DataFrame(frame).to_csv(
                        folder / f"S{sid:02d}T{task:02d}R01.csv", index=False
                    )
                pd.DataFrame(
                    {
                        "Task Code (Task ID)": ["fall (20)"],
                        "Trial ID": [1],
                        "Fall_onset_frame": [31],
                        "Fall_impact_frame": [100],
                    }
                ).to_excel(labels / f"{subject}_label.xlsx", index=False)
            spec["audit_reference"] = {
                "trials": 20,
                "fall_trials": 10,
                "subjects": 10,
                "windows": 220,
                "fall_windows": 110,
            }
            out = root / "src/results/preprocessing/kfall"
            first = prepare(config, out, root)
            self.assertFalse(first["reused"])
            self.assertEqual(first["windows"], 220)
            before = {
                p.name: (file_hash(p), p.stat().st_mtime_ns) for p in out.iterdir() if p.is_file()
            }
            second = prepare(config, out, root)
            self.assertTrue(second["reused"])
            self.assertEqual(
                before,
                {
                    p.name: (file_hash(p), p.stat().st_mtime_ns)
                    for p in out.iterdir()
                    if p.is_file()
                },
            )
            bad = copy.deepcopy(config)
            bad["preprocessing"]["stride_seconds"] = 0.2
            with self.assertRaises(ValueError):
                prepare(bad, out, root)
            raw = next(sensor.rglob("*.csv"))
            original = raw.read_bytes()
            raw.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                prepare(config, out, root)
            raw.write_bytes(original)
            trials = out / "trials.csv"
            original = trials.read_bytes()
            trials.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                load(out, config)
            trials.write_bytes(original)
            bad = copy.deepcopy(config)
            bad["datasets"]["kfall"]["audit_reference"]["windows"] = 221
            rejected = root / "src/results/preprocessing/rejected"
            with self.assertRaises(ValueError):
                prepare(bad, rejected, root)
            self.assertFalse(rejected.exists())
            attempts = list(rejected.parent.glob("rejected.building_*"))
            self.assertEqual(len(attempts), 1)
            self.assertTrue((attempts[0] / "failure.json").exists())
            with self.assertRaises((FileNotFoundError, ValueError)):
                load(attempts[0], bad)
            self.assertFalse(
                any(
                    Path(getattr(module, "__file__", ""))
                    .resolve()
                    .is_relative_to(R2.parent / "code")
                    for module in list(sys.modules.values())
                    if getattr(module, "__file__", None)
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
