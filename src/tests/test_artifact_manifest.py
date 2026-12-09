"""Late process output must not invalidate static results; result tampering must."""

import tempfile
import unittest
from pathlib import Path

from artifact_manifest import static_manifest, verify_manifest

R2 = Path(__file__).resolve().parents[1]


class ArtifactManifestSafety(unittest.TestCase):
    def test_late_log_append_preserves_static_verification(self):
        with tempfile.TemporaryDirectory(dir=R2 / "results/verification") as directory:
            root = Path(directory)
            (root / "results_selected.csv").write_text("original results")
            log = root / "finalize.out.log"
            log.write_text("waiting")
            manifest = static_manifest(root)
            log.write_text("waiting\nfinished")
            self.assertEqual(verify_manifest(root, manifest), 1)
            (root / "results_selected.csv").write_text("changed results")
            with self.assertRaisesRegex(ValueError, "Static artifact changed"):
                verify_manifest(root, manifest)


if __name__ == "__main__":
    unittest.main()
