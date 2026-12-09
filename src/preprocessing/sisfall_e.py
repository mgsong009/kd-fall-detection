"""SisFall nine-channel view for E, aligned exactly to the verified C windows."""

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .kfall import KFallDataset, _compute_statistics, file_hash
from .sisfall import SisFallDataset, read_sensor, verify_sources

FEATURES = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ", "MmaAccX", "MmaAccY", "MmaAccZ"]
SCALE = np.asarray([32 / 8192] * 3 + [4000 / 65536] * 3 + [16 / 16384] * 3)
ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


class SisFallNineDataset(KFallDataset):
    """Use KFall's common view/normalization contract with verified SisFall metadata."""

    def __init__(self, directory, source_directory):
        self.directory = Path(directory).resolve()
        self.summary = _read(self.directory / "summary.json")
        if self.summary["status"] != "passed" or self.summary["dataset"] != "sisfall_e_nine":
            raise ValueError("Verified E nine-channel preparation required")
        if self.summary["preparation_code_sha256"] != file_hash(__file__):
            raise ValueError("E preparation code changed")
        source = SisFallDataset(source_directory)
        verify_sources(source_directory)
        if self.summary["source_summary_sha256"] != file_hash(source.directory / "summary.json"):
            raise ValueError("C SisFall source changed")
        for name, sha in self.summary["files"].items():
            if file_hash(self.directory / name) != sha:
                raise ValueError("E prepared file changed: " + name)
        self.windows = np.load(self.directory / "windows.npy", mmap_mode="r")
        with np.load(self.directory / "window_index.npz", allow_pickle=False) as index:
            self.index = {key: index[key] for key in index.files}
        self.splits = _read(self.directory / "splits.json")
        self.normalization = _read(self.directory / "normalization.json")
        self.features = FEATURES
        self.classes = self.summary["effective_config"]["classes"]["names"]
        self.trial_truth = source.trial_truth
        if (
            self.windows.shape != (len(self.index["label"]), 50, 9)
            or self.summary["window_count"] != len(self.windows)
            or not np.array_equal(self.index["window_id"], source.index["window_id"])
            or not np.array_equal(self.index["label"], source.index["label"])
            or not np.array_equal(self.index["trial_index"], source.index["trial_index"])
        ):
            raise ValueError("E/C window identity or shape differs")


def prepare(source_directory, directory):
    """Add MMA8451Q acceleration to the verified six-channel SisFall windows.

    Produces (N, 50, 9) windows with the same IDs, labels and split.
    """
    source = SisFallDataset(source_directory)
    verify_sources(source_directory)
    out = Path(directory).resolve()
    if not out.is_relative_to((ROOT / "src/results/preprocessing").resolve()):
        raise ValueError("E preparation must stay under src/results/preprocessing")
    if out.exists():
        return SisFallNineDataset(out, source_directory).summary
    attempt = out.with_name(out.name + ".building_" + uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True)
    trials = _read(source.directory / "trials.json")
    raw_root = ROOT / source.summary["effective_config"]["sisfall"]["sensor_path"]
    data = np.lib.format.open_memmap(
        attempt / "windows.npy", mode="w+", dtype=np.float32, shape=(len(source.windows), 50, 9)
    )
    try:
        for i, trial in enumerate(trials):
            rows = np.flatnonzero(source.index["trial_index"] == i)
            if len(rows) != trial["windows"] or not len(rows):
                raise ValueError("C trial window count differs: " + trial["file"])
            raw = read_sensor(raw_root / trial["file"])
            converted = resample_poly(
                raw * SCALE, 1, 2, axis=0, window=("kaiser", 5.0), padtype="constant"
            )
            starts = source.index["start_row"][rows]
            windows = converted[starts[:, None] + np.arange(50)[None, :]].astype(np.float32)
            if not np.array_equal(windows[:, :, :6], source.windows[rows]):
                raise ValueError("E/C six-channel values differ: " + trial["file"])
            data[rows] = windows
            if (i + 1) % 500 == 0:
                print(f"E nine-channel windows {i + 1}/{len(trials)}", flush=True)
        data.flush()
        for name in [
            "window_index.npz",
            "splits.json",
            "trials.json",
            "source_manifest.json",
            "exclusions.json",
            "source_audit.json",
        ]:
            shutil.copy2(source.directory / name, attempt / name)
        split = source.splits["folds"][0]["subjects"]
        train = np.flatnonzero(np.isin(source.index["subject"], split["train"]))
        if not len(train) or len(train) != source.normalization["folds"][0]["training_windows"]:
            raise ValueError("C SisFall training selection differs")
        occurrences, mean, m2 = _compute_statistics(data, train, list(range(9)))
        rules = source.normalization["rules"]
        std = np.sqrt(m2 / (occurrences - rules["std_ddof"]))
        scale = np.where(std < rules["minimum_std"], rules["small_std_scale"], std)
        old = source.normalization["folds"][0]
        if (
            occurrences != old["sample_occurrences"]
            or not np.allclose(mean[:6], old["mean"], atol=1e-10, rtol=0)
            or not np.allclose(scale[:6], old["scale"], atol=1e-10, rtol=0)
        ):
            raise ValueError("E/C first-six normalization differs")
        _write(
            attempt / "normalization.json",
            {
                "features": FEATURES,
                "rules": rules,
                "folds": [
                    {
                        "fold": 0,
                        "training_subjects": split["train"],
                        "training_windows": len(train),
                        "sample_occurrences": occurrences,
                        "mean": mean.tolist(),
                        "scale": scale.tolist(),
                        "std": std.tolist(),
                    }
                ],
            },
        )
        files = {p.name: file_hash(p) for p in attempt.iterdir() if p.is_file()}
        summary = {
            "status": "passed",
            "dataset": "sisfall_e_nine",
            "effective_config": source.summary["effective_config"],
            "features": FEATURES,
            "data_content_id": hashlib.sha256(
                (files["windows.npy"] + files["window_index.npz"]).encode()
            ).hexdigest(),
            "split_id": files["splits.json"],
            "normalization_id": files["normalization.json"],
            "files": files,
            "preparation_code_sha256": file_hash(__file__),
            "source_summary_sha256": file_hash(source.directory / "summary.json"),
            "trial_count": len(trials),
            "subject_count": source.summary["subject_count"],
            "window_count": len(data),
            "fall_windows": source.summary["fall_windows"],
            "additional_sensor": "MMA8451Q",
            "additional_scale_g_per_bit": 16 / 16384,
        }
        _write(attempt / "summary.json", summary)
        del data
        attempt.rename(out)
        return SisFallNineDataset(out, source_directory).summary
    except BaseException as error:
        _write(attempt / "failure.json", {"status": "failed", "error": repr(error)})
        raise
