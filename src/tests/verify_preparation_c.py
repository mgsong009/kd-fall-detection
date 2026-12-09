"""Independent full-index checks and per-trial raw sensor/window checks for C."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from preprocessing.kfall import _compute_statistics
from preprocessing.sisfall import SisFallDataset, verify_sources


def verify(directory):
    data = SisFallDataset(directory)
    verify_sources(directory)
    config = data.summary["effective_config"]
    root = R2.parent
    raw_root = root / config["sisfall"]["sensor_path"]
    label_root = root / config["sisfall"]["label_path"]
    trials = json.loads((Path(directory) / "trials.json").read_text(encoding="utf-8"))
    excluded = set(config["sisfall"].get("excluded_trials", []))
    raw_paths = {
        p.relative_to(raw_root).as_posix()
        for p in raw_root.rglob("*.txt")
        if p.name.startswith(("D", "F"))
    }
    selected_paths = {t["file"] for t in trials}
    if selected_paths != raw_paths - excluded or excluded & selected_paths:
        raise ValueError("Independent trial exclusion/coverage differs")
    offset = 0
    floor_positive = 0
    for tid, trial in enumerate(trials):
        raw = np.loadtxt(
            (raw_root / trial["file"])
            .read_text(encoding="utf-8-sig")
            .strip()
            .replace(";", "")
            .splitlines(),
            delimiter=",",
        )
        physical = raw[:, :6] * np.array([32 / 8192] * 3 + [4000 / 65536] * 3)
        converted = resample_poly(
            physical, 1, 2, axis=0, window=("kaiser", 5.0), padtype="constant"
        )
        onset = impact = None
        if trial["label"]:
            labels = np.loadtxt(label_root / trial["file"])
            fall = np.flatnonzero(labels == 2)
            if len(labels) != len(raw) or not len(fall):
                raise ValueError("Independent fall source alignment failed")
            onset, impact = (int(fall[0]) + 1) // 2, int(fall[-1]) // 2
            floor_onset = int(fall[0]) // 2
        stop = len(converted) if impact is None else min(len(converted), impact + 51)
        starts = np.arange(0, stop - 49, 10)
        labels = np.zeros(len(starts), dtype=np.int8)
        if onset is not None:
            # Count the intersection of two inclusive sample intervals independently.
            overlap = np.maximum(
                0, np.minimum(starts + 49, stop - 1) - np.maximum(starts, onset) + 1
            )
            labels = (overlap >= 20).astype(np.int8)
            floor_positive += int(
                (np.maximum(0, starts + 50 - np.maximum(starts, floor_onset)) >= 20).sum()
            )
        rows = slice(offset, offset + len(starts))
        if not np.array_equal(data.index["start_row"][rows], starts) or not np.array_equal(
            data.index["label"][rows], labels
        ):
            raise ValueError("Independent window/label mismatch: " + trial["file"])
        if not np.all(data.index["trial_index"][rows] == tid) or not np.all(
            data.index["subject"][rows] == trial["subject"]
        ):
            raise ValueError("Independent trial/subject index mismatch")
        probes = np.unique([0, len(starts) // 2, len(starts) - 1])
        for pos in probes:
            expected = converted[starts[pos] : starts[pos] + 50].astype(np.float32)
            if not np.array_equal(data.windows[offset + pos], expected):
                raise ValueError("Stored raw window differs: " + trial["file"])
        offset += len(starts)
        if (tid + 1) % 1000 == 0:
            print(f"C independent preparation {tid + 1}/{len(trials)}", flush=True)
    if offset != len(data.windows):
        raise ValueError("Independent window count mismatch")
    stats = data.fit_normalization(0, data.features)
    split = data.splits["folds"][0]["subjects"]
    indices = np.flatnonzero(np.isin(data.index["subject"], split["train"]))
    n, mean, m2 = _compute_statistics(data.windows, indices, list(range(6)))
    if not np.allclose(mean, stats["mean"], atol=1e-12, rtol=0) or not np.allclose(
        np.sqrt(m2 / n), stats["scale"], atol=1e-12, rtol=0
    ):
        raise ValueError("Training-only normalization differs")
    total, sums, squares = 0, np.zeros(6), np.zeros(6)
    for batch in data.view(0, "train", data.features, stats).batches(512):
        flat = batch["x"].reshape(-1, 6).astype(np.float64)
        total += len(flat)
        sums += flat.sum(axis=0)
        squares += (flat**2).sum(axis=0)
    if not np.allclose(sums / total, 0, atol=1e-6) or not np.allclose(
        np.sqrt(squares / total), 1, atol=1e-6
    ):
        raise ValueError("Normalized batches are not centered/scaled")
    return {
        "status": "passed",
        "trials_checked": len(trials),
        "windows_labels_checked": offset,
        "raw_windows_checked": sum(min(3, t["windows"]) for t in trials),
        "fall_windows": int(data.index["label"].sum()),
        "floor_onset_alternative_fall_windows": floor_positive,
        "reference_fall_windows": 12844,
        "onset_mapping_explains_reference_difference": floor_positive == 12844,
        "excluded_trials": sorted(excluded),
        "training_subjects": split["train"],
        "validation_subjects": split["validation"],
        "normalized_mean": (sums / total).tolist(),
        "normalized_rms": np.sqrt(squares / total).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    result = verify(args.directory)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
