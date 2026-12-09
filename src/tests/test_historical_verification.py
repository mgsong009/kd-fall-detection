"""Reject incomplete runs and altered preserved sources without running training."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2 / "tests"))
from verify_historical import verify


class HistoricalVerificationSafety(unittest.TestCase):
    def test_incomplete_run_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=R2 / "results/verification") as directory:
            out = Path(directory)
            (out / "run.json").write_text(json.dumps({"status": "running", "experiment": "A"}))
            with self.assertRaisesRegex(ValueError, "completed run"):
                verify(out)

    def test_changed_snapshot_is_rejected_before_verification(self):
        with tempfile.TemporaryDirectory(dir=R2 / "results/verification") as directory:
            out = Path(directory)
            (out / "run.json").write_text(json.dumps({"status": "passed", "experiment": "A"}))
            (out / "identity.json").write_text(
                json.dumps(
                    {"source_code_hashes": {"run.py": hashlib.sha256(b"original").hexdigest()}}
                )
            )
            (out / "local_manifest.json").write_text("{}")
            snapshot = out / "reproducibility/src"
            snapshot.mkdir(parents=True)
            (snapshot / "run.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "execution source differs"):
                verify(out)

    def test_unrelated_directory_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "within src/results"):
            verify(R2)


if __name__ == "__main__":
    unittest.main()
