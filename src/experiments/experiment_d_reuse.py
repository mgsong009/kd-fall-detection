"""Read-only A/B eligibility audit for D; every approved job cites a completion marker."""

import json
from pathlib import Path

import numpy as np

from preprocessing.kfall import file_hash

R2 = Path(__file__).resolve().parents[1]
ROOT = R2.parent
STUDENTS = ["tinycnn_f8", "tinycnn_f4", "tinycnn_f2", "tinycnn_f1"]


def read(path):
    """Load a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records(source):
    """Map job_id to (marker path, record) for a run's completion markers."""
    return {
        r["job"]["job_id"]: (p, r) for p in (source / "completed").glob("*.json") for r in [read(p)]
    }


def reference(source, item):
    """Build a reuse reference citing a completion marker and its hash."""
    path, record = item
    return {
        "run_directory": str(source),
        "source_job_id": record["job"]["job_id"],
        "marker": path.name,
        "marker_sha256": file_hash(path),
    }


def arrays_equal(left, right, keys):
    """Raise unless the given arrays are equal in two .npz files."""
    with np.load(left) as a, np.load(right) as b:
        for key in keys:
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"D A/B cache differs: {key}: {left} vs {right}")


def approve_reuse(config, dataset):
    """Verify A/B sources against D's protocol and data; return 75 approved references."""
    from tests.verify_historical import verify

    sources = {name: (ROOT / path).resolve() for name, path in config["reuse_sources"].items()}
    for name, source in sources.items():
        if source.parent != R2 / "results" / ("experiment_" + name.lower()):
            raise ValueError("Unexpected D reuse source: " + str(source))
        if read(source / "finalization.json")["status"] != "passed":
            raise ValueError("D reuse source not finalized: " + name)
        result = verify(source)
        if result["status"] != "passed" or result["smoke_only"]:
            raise ValueError("D reuse source independent verification failed: " + name)
    a, b = (sources[n] for n in ["A", "B"])
    ia, ib = (read(p / "identity.json") for p in [a, b])
    ca, cb = (read(p / "config.json") for p in [a, b])
    for name in ["versions"]:
        if ia[name] != ib[name]:
            raise ValueError("A/B runtime differs")
    for name in ["training", "evaluation", "reproducibility", "classes", "preprocessing"]:
        if ca[name] != cb[name] or cb[name] != config[name]:
            raise ValueError("A/B/D protocol differs: " + name)
    for name in ["models/base.py", "models/cnn4.py", "models/tinycnn.py", "models/__init__.py"]:
        if (
            ia["source_code_hashes"][name] != ib["source_code_hashes"][name]
            or file_hash(R2 / name) != ib["source_code_hashes"][name]
        ):
            raise ValueError("A/B/D learning source differs: " + name)
    for name in ["splits.json", "window_index.npz", "trials.csv"]:
        if (
            ia["prepared_files"][name] != ib["prepared_files"][name]
            or file_hash(dataset.directory / name) != ib["prepared_files"][name]
        ):
            raise ValueError("A/B/D data index or annotations differ: " + name)
    pa, pb = (Path(i["prepared_directory"]) for i in [ia, ib])
    if dataset.directory.resolve() != pb.resolve():
        raise ValueError("D must use B prepared data")
    wa, wb = (np.load(p / "windows.npy", mmap_mode="r") for p in [pa, pb])
    if wa.shape != (310512, 50, 6) or wb.shape != (310512, 50, 9):
        raise ValueError("A/B input shapes differ")
    for start in range(0, len(wa), 2048):
        if not np.array_equal(wa[start : start + 2048], wb[start : start + 2048, :, :6]):
            raise ValueError("A/B six-axis window differs at " + str(start))
    na, nb = (read(p / "normalization.json") for p in [pa, pb])
    if na["features"] != nb["features"][:6] or na["rules"] != nb["rules"]:
        raise ValueError("A/B six-axis normalization rule differs")
    for old, new in zip(na["folds"], nb["folds"]):
        for key, value in old.items():
            actual = new[key]
            if isinstance(value, list) and key in ["mean", "std", "scale", "small_std_features"]:
                actual = actual[: len(value)]
            if value != actual:
                raise ValueError(f"A/B normalization differs: fold {old['fold']} {key}")
    ra, rb = records(a), records(b)
    approved = {}
    for fold in range(5):
        prefix = f"fold{fold}"
        for teacher in ["cnn4_6ch", "cnn4_9ch"]:
            key = f"{prefix}/teacher/{teacher}"
            approved[key] = reference(b, rb[key])
        ak = f"{prefix}/teacher/cnn4"
        bk = f"{prefix}/teacher/cnn4_6ch"
        nine = f"{prefix}/teacher/cnn4_9ch"
        for part in ["train", "validation"]:
            left = a / ra[ak][1]["directory"] / (part + "_probability.npz")
            right = b / rb[bk][1]["directory"] / (part + "_probability.npz")
            nine_path = b / rb[nine][1]["directory"] / (part + "_probability.npz")
            arrays_equal(
                left, right, ["window_id", "probability", "labels", "trial_ids", "trial_truth"]
            )
            arrays_equal(left, nine_path, ["window_id", "labels", "trial_ids", "trial_truth"])
        for student in STUDENTS:
            init = f"{prefix}/initial/{student}"
            approved[init] = reference(a, ra[init])
            for mode in ["alone", "cnn4_6ch"]:
                source_key = f"{prefix}/student/{student}/" + (
                    "cnn4" if mode == "cnn4_6ch" else mode
                )
                approved[f"{prefix}/student/{student}/{mode}"] = reference(a, ra[source_key])
        ai = f"{prefix}/initial/tinycnn_f8"
        bi = ai
        if file_hash(a / ra[ai][1]["directory"] / "initial.weights.h5") != file_hash(
            b / rb[bi][1]["directory"] / "initial.weights.h5"
        ):
            raise ValueError("A/B f8 initial weights differ")
        for mode in ["alone", "cnn4_6ch"]:
            ak = f"{prefix}/student/tinycnn_f8/" + ("cnn4" if mode == "cnn4_6ch" else mode)
            bk = f"{prefix}/student/tinycnn_f8/" + mode
            arrays_equal(
                a / ra[ak][1]["directory"] / "test_predictions.npz",
                b / rb[bk][1]["directory"] / "test_predictions.npz",
                ["window_id", "probability", "labels", "trial_ids", "trial_truth"],
            )
        key = f"{prefix}/student/tinycnn_f8/cnn4_9ch"
        approved[key] = reference(b, rb[key])
        if rb[key][1]["initial_weights_id"] != file_hash(
            a / ra[ai][1]["directory"] / "initial.weights.h5"
        ):
            raise ValueError("B KD9 f8 initial dependency differs from A")
    if len(approved) != 75:
        raise ValueError("D reuse approval count differs")
    return approved, {
        "status": "passed",
        "sources": {k: str(v) for k, v in sources.items()},
        "approved_jobs": 75,
        "new_student_trainings": 15,
        "six_axis_windows_equal": True,
        "normalization_values_equal": True,
        "teacher_6ch_probability_equal": True,
        "f8_controls_equal": True,
        "nine_channel_ids_equal": True,
    }
