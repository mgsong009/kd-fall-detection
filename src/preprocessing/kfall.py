"""KFall windows and model-specific batches; no model or experiment code."""

import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path):
    """Return the SHA-256 hex digest of a file, read in 1 MiB blocks."""
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class WindowData:
    """One immutable selection of raw windows, channels and normalization."""

    def __init__(self, dataset, indices, fold, channels, normalization, part=None, subset=None):
        self.dataset, self.fold, self.part = dataset, fold, part
        self.indices = np.asarray(indices)
        if self.indices.dtype.kind not in "iu":
            raise ValueError("Window indices must be integers")
        self.features = tuple(channels)
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Channels must be nonempty and unique")
        self.columns = [dataset.features.index(c) for c in channels]
        if (
            self.indices.ndim != 1
            or len(np.unique(self.indices)) != len(self.indices)
            or np.any(self.indices < 0)
            or np.any(self.indices >= len(dataset.windows))
        ):
            raise ValueError("Window selection must contain unique valid indices")
        stats = normalization
        source_features = normalization["features"]
        columns = [source_features.index(c) for c in channels]
        self.mean = np.asarray(stats["mean"], dtype=np.float64)[columns]
        self.scale = np.asarray(stats["scale"], dtype=np.float64)[columns]
        if (
            not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Normalization must be finite with positive scales")
        self.normalization_source = stats
        if not self.normalization_source:
            raise ValueError("Normalization provenance is required")
        self.dataset_id = dataset.summary["data_content_id"]
        self.split_id = dataset.summary["split_id"]
        self.normalization_id = stats["normalization_id"]
        self.class_order = dataset.classes
        self.positive_class = dataset.summary["effective_config"]["classes"]["positive"]
        self.subset = subset
        self.units = dataset.summary["effective_config"]["datasets"]["kfall"]["units"]

    @property
    def shape(self):
        """Per-window input shape: (time steps, selected channels)."""
        return (self.dataset.windows.shape[1], len(self.features))

    @property
    def ids(self):
        """Window ID strings of the selected windows."""
        return self.dataset.index["window_id"][self.indices]

    @property
    def labels(self):
        """Window-level class index of each selected window."""
        return self.dataset.index["label"][self.indices]

    @property
    def trial_ids(self):
        """Trial index of each selected window."""
        return self.dataset.index["trial_index"][self.indices]

    @property
    def trial_truth(self):
        """Trial-level class index of each selected window."""
        return self.dataset.trial_truth[self.trial_ids]

    def __len__(self):
        return len(self.indices)

    def batches(self, batch_size, order=None):
        """Yield normalized batches; x is float32 (batch, time, channels).

        order gives positions within this view, e.g. a shuffled permutation.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Batch size must be a positive integer")
        positions = np.arange(len(self)) if order is None else np.asarray(order)
        if (
            positions.ndim != 1
            or positions.dtype.kind not in "iu"
            or np.any(positions < 0)
            or np.any(positions >= len(self))
        ):
            raise ValueError("Invalid batch positions")
        for offset in range(0, len(positions), batch_size):
            rows = self.indices[positions[offset : offset + batch_size]]
            raw = self.dataset.windows[
                rows[:, None, None],
                np.arange(self.shape[0])[None, :, None],
                np.asarray(self.columns)[None, None, :],
            ].astype(np.float64)
            np.subtract(raw, self.mean, out=raw)
            np.divide(raw, self.scale, out=raw)
            yield {
                "x": raw.astype(np.float32),
                "y": self.dataset.index["label"][rows],
                "window_id": self.dataset.index["window_id"][rows],
                "trial_id": self.dataset.index["trial_index"][rows],
                "subject_id": self.dataset.index["subject"][rows],
            }


class KFallDataset:
    """Verified prepared windows (N, time, features), index, splits and statistics."""

    def __init__(self, directory, expected_config=None):
        import pandas as pd

        self.directory = Path(directory).resolve()
        self.summary = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        if self.summary["status"] != "passed" or self.summary["dataset"] != "kfall":
            raise ValueError("A verified KFall prepared dataset is required")
        for name, key in [
            ("windows.npy", "windows_sha256"),
            ("window_index.npz", "index_sha256"),
            ("splits.json", "split_id"),
            ("normalization.json", "normalization_id"),
        ]:
            if file_hash(self.directory / name) != self.summary[key]:
                raise ValueError("Prepared data changed: " + name)
        if "trials_sha256" in self.summary:
            for name, key in [
                ("trials.csv", "trials_sha256"),
                ("source_manifest.json", "source_manifest_sha256"),
            ]:
                if file_hash(self.directory / name) != self.summary[key]:
                    raise ValueError("Prepared data changed: " + name)
            if self.summary.get("preparation_code_sha256") != file_hash(__file__):
                raise ValueError(
                    "Preprocessing code changed; prepare a new dataset in a new directory"
                )
        if expected_config is not None:
            original = self.summary["effective_config"]
            for key in ["datasets", "preprocessing", "reproducibility", "classes"]:
                if original[key] != expected_config[key]:
                    raise ValueError("Prepared data protocol mismatch: " + key)
            expected = expected_config.get("prepared_identity", {})
            if expected:
                for key in [
                    "data_content_id",
                    "windows_sha256",
                    "index_sha256",
                    "split_id",
                    "normalization_id",
                ]:
                    if self.summary[key] != expected[key]:
                        raise ValueError("Prepared identity differs: " + key)
                if file_hash(self.directory / "trials.csv") != expected["trials_sha256"]:
                    raise ValueError("Prepared data changed: trials.csv")
        self.windows = np.load(self.directory / "windows.npy", mmap_mode="r")
        with np.load(self.directory / "window_index.npz", allow_pickle=False) as data:
            self.index = {key: data[key] for key in data.files}
        self.splits = json.loads((self.directory / "splits.json").read_text(encoding="utf-8"))
        self.normalization = json.loads(
            (self.directory / "normalization.json").read_text(encoding="utf-8")
        )
        self.features = self.summary["features"]
        self.classes = self.summary["effective_config"]["classes"]["names"]
        self.trial_truth = (
            pd.read_csv(self.directory / "trials.csv")
            .trial_class.map({name: i for i, name in enumerate(self.classes)})
            .to_numpy()
        )
        if not np.isfinite(self.trial_truth).all():
            raise ValueError("Unknown trial class")
        if (
            self.windows.ndim != 3
            or self.windows.dtype != np.float32
            or self.windows.shape[2] != len(self.features)
            or any(len(v) != len(self.windows) for v in self.index.values())
            or len(np.unique(self.index["window_id"])) != len(self.windows)
            or not np.isin(self.index["label"], np.arange(len(self.classes))).all()
            or np.any(self.index["trial_index"] < 0)
            or np.any(self.index["trial_index"] >= len(self.trial_truth))
        ):
            raise ValueError("Prepared window/index/trial dimensions or labels differ")

    @property
    def folds(self):
        """Fold numbers defined in splits.json."""
        return [f["fold"] for f in self.splits["folds"]]

    def fit_normalization(self, fold, channels, subjects=None):
        """Fit raw training windows, or project the verified full-fold statistics."""
        split = next(f for f in self.splits["folds"] if f["fold"] == fold)
        training = split["subjects"]["train"]
        if subjects is not None and (
            not subjects
            or len(set(subjects)) != len(subjects)
            or not set(subjects) <= set(training)
        ):
            raise ValueError("Normalization subjects must be a unique training subset")
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("Normalization channels must be nonempty and unique")
        columns = [self.features.index(c) for c in channels]
        selected = training if subjects is None else sorted(subjects)
        indices = np.flatnonzero(np.isin(self.index["subject"], selected))
        rules = self.normalization["rules"]
        if subjects is None or set(selected) == set(training):
            stored = next(n for n in self.normalization["folds"] if n["fold"] == fold)
            if set(stored["training_subjects"]) != set(training) or stored[
                "training_windows"
            ] != len(indices):
                raise ValueError("Stored normalization does not match the training split")
            mean = np.asarray(stored["mean"])[columns]
            scale = np.asarray(stored["scale"])[columns]
            occurrences = stored["sample_occurrences"]
        else:
            occurrences, mean, m2 = _compute_statistics(self.windows, indices, columns)
            std = np.sqrt(m2 / (occurrences - rules["std_ddof"]))
            scale = np.where(std < rules["minimum_std"], rules["small_std_scale"], std)
        record = {
            "features": list(channels),
            "units": self.summary["effective_config"]["datasets"]["kfall"]["units"],
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "training_subjects": list(selected),
            "training_window_ids_hash": _window_ids_hash(self.index["window_id"][indices]),
            "source_dataset_id": self.summary["data_content_id"],
            "statistics_rules": rules,
            "training_windows": len(indices),
            "sample_occurrences": occurrences,
            "fold": fold,
        }
        record["normalization_id"] = (
            self.summary["normalization_id"]
            if set(selected) == set(training)
            and "orientation" not in self.summary["effective_config"]["datasets"]["kfall"]
            else hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        )
        return record

    def view(
        self, fold, part, channels, normalization, subjects=None, *, count=None, balanced_only=False
    ):
        """Return a WindowData for one fold part.

        Optionally restrict training subjects or take a small class-balanced subset.
        """
        if part not in ["train", "validation", "test"]:
            raise ValueError("Unknown data part")
        split = next(f for f in self.splits["folds"] if f["fold"] == fold)
        available = split["subjects"][part]
        if subjects is not None and (
            part != "train" or not subjects or not set(subjects) <= set(available)
        ):
            raise ValueError("Subject subset must belong to the training split")
        subjects = available if subjects is None else subjects
        if any(
            set(split["subjects"][a]) & set(split["subjects"][b])
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
        ):
            raise ValueError("Subject leakage")
        indices = np.flatnonzero(np.isin(self.index["subject"], subjects))
        required = {
            "features",
            "units",
            "mean",
            "scale",
            "training_subjects",
            "training_window_ids_hash",
            "source_dataset_id",
            "statistics_rules",
            "normalization_id",
        }
        if not required <= normalization.keys():
            raise ValueError("Normalization provenance fields are missing")
        if normalization["source_dataset_id"] == self.summary["data_content_id"]:
            fitted_subjects = normalization["training_subjects"]
            if not set(fitted_subjects) <= set(split["subjects"]["train"]):
                raise ValueError("Normalization contains validation/test subjects")
            fitted = np.flatnonzero(np.isin(self.index["subject"], fitted_subjects))
            if (
                _window_ids_hash(self.index["window_id"][fitted])
                != normalization["training_window_ids_hash"]
            ):
                raise ValueError("Normalization training selection differs")
            if part == "train" and set(subjects) != set(fitted_subjects):
                raise ValueError("Training subjects differ from normalization subjects")
        elif (
            not normalization["source_dataset_id"] or not normalization["training_window_ids_hash"]
        ):
            raise ValueError("External normalization source must be explicit")
        subset = (
            None
            if count is None
            else {
                "kind": "class_balanced",
                "count": count,
                "parent_part": part,
                "balanced_only": balanced_only,
            }
        )
        if count is not None:
            if part == "test" or isinstance(count, bool) or count < 2:
                raise ValueError("Small subsets are for train/validation only")
            selected = []
            positive = self.classes.index(self.summary["effective_config"]["classes"]["positive"])
            labels = sorted(set(self.index["label"][indices].tolist()))
            for i, label in enumerate(labels):
                quota = count // len(labels) + int(i < count % len(labels))
                candidates = indices[self.index["label"][indices] == label]
                if label != positive and not balanced_only:
                    negatives = candidates[
                        self.trial_truth[self.index["trial_index"][candidates]] != positive
                    ]
                    if not len(negatives):
                        raise ValueError("No negative trial in smoke subset")
                    candidates = np.concatenate(
                        [negatives[:1], candidates[candidates != negatives[0]]]
                    )
                if len(candidates) < quota:
                    raise ValueError("Insufficient class examples")
                selected.extend(candidates[:quota])
            indices = np.sort(np.asarray(selected, dtype=np.int64))
            if (
                len(set(self.index["label"][indices])) != 2
                or len(set(self.trial_truth[self.index["trial_index"][indices]])) != 2
            ):
                raise ValueError("Both window and trial classes are required")
        return WindowData(self, indices, fold, channels, normalization, part, subset)


def load(prepared_dir, expected_protocol=None):
    """Open a prepared KFall directory as a KFallDataset."""
    return KFallDataset(prepared_dir, expected_protocol)


def _window_ids_hash(ids):
    """Hash an array of window IDs for normalization provenance."""
    return hashlib.sha256(np.asarray(ids).tobytes()).hexdigest()


def _compute_statistics(windows, indices, columns, batch_size=512):
    """Stream per-channel (count, mean, M2) over the selected windows."""
    count, mean, m2 = 0, np.zeros(len(columns)), np.zeros(len(columns))
    for offset in range(0, len(indices), batch_size):
        batch = windows[indices[offset : offset + batch_size]][:, :, columns]
        flat = batch.reshape(-1, len(columns)).astype(np.float64)
        n = len(flat)
        other_mean = flat.mean(axis=0)
        other_m2 = ((flat - other_mean) ** 2).sum(axis=0)
        delta = other_mean - mean
        total = count + n
        mean += delta * n / total
        m2 += other_m2 + delta**2 * count * n / total
        count = total
    if count == 0:
        raise ValueError("No raw training samples for normalization")
    return count, mean, m2


def layout(length, onset, impact, window=50, stride=10, postimpact=50, overlap=20):
    """Return (starts, ends, fall_mask, stop) for one trial's sliding windows.

    Fall trials stop postimpact samples after impact; a window is positive when it
    covers at least `overlap` samples from onset onward.
    """
    stop = length if impact is None else min(length, impact + postimpact + 1)
    starts = np.arange(0, max(0, stop - window + 1), stride, dtype=np.int32)
    ends = starts + window
    covered = (
        np.zeros(len(starts), dtype=np.int32)
        if onset is None
        else np.maximum(0, ends - np.maximum(starts, onset))
    )
    return starts, ends, covered >= overlap, stop


import csv
import io
import re
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

# Migrated numerical rules live here; no legacy modules are imported.
digest = file_hash


def write_json(path, value):
    """Write indented UTF-8 JSON, rejecting NaN and infinity."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def sha(raw):
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(raw).hexdigest()


def task_class(task, rules, classes):
    """Map a task number to exactly one class name via the fall/ADL task ranges."""
    hits = []
    for key, class_key in [("fall_ranges", "positive"), ("adl_ranges", "negative")]:
        if any(low <= task <= high for low, high in rules[key]):
            hits.append(classes[class_key])
    if len(hits) != 1:
        raise ValueError(f"Unmapped or ambiguous task: {task}")
    return hits[0]


def parse_integer(value):
    """Convert an integral label cell to int; raise on missing or fractional values."""
    if pd.isna(value) or not np.isfinite(float(value)) or not float(value).is_integer():
        raise ValueError(f"Expected integer label value, received {value!r}")
    return int(value)


def _orientation_features(frame, spec):
    """Transform raw degree angles before windowing or normalization."""
    rules = spec["orientation"]
    if rules != {
        "roll_column": "EulerX",
        "pitch_column": "EulerY",
        "angle_unit": "degrees",
        "pitch_divisor": 90.0,
        "excluded_column": "EulerZ",
        "calculation_dtype": "float64",
    }:
        raise ValueError("Unsupported orientation contract")
    angles = frame[[rules["roll_column"], rules["pitch_column"]]].to_numpy(dtype=np.float64)
    if not np.isfinite(angles).all():
        raise ValueError("Nonfinite orientation inputs")
    radians = angles[:, 0] * (np.pi / 180.0)
    return {
        "roll_sin": np.sin(radians),
        "roll_cos": np.cos(radians),
        "pitch_scaled": angles[:, 1] / rules["pitch_divisor"],
    }


def _feature_matrix(frame, features, spec):
    """Return the requested features as float64, deriving orientation if configured."""
    if "orientation" not in spec:
        return frame[features].to_numpy(dtype=np.float64)
    derived = _orientation_features(frame, spec)
    return np.column_stack(
        [derived[c] if c in derived else frame[c].to_numpy(dtype=np.float64) for c in features]
    )


def _audit_sources(root, dataset_name, config, derived, progress_every):
    """Audit raw sensor and label files; return (summary, trial inventory, manifest)."""
    spec = config["datasets"][dataset_name]
    sensor_root = root / spec["sensor_path"]
    label_root = root / spec["label_path"]
    columns = spec["columns"]
    errors, warnings, inventory = [], [], []
    source_hashes, labels, used_labels, trial_keys = {}, {}, set(), set()
    features = list(dict.fromkeys(col for group in spec["feature_sets"].values() for col in group))
    if "orientation" in spec:
        features = [c for c in features if c not in ["roll_sin", "roll_cos", "pitch_scaled"]]
        features += [spec["orientation"]["roll_column"], spec["orientation"]["pitch_column"]]
    bounds = {col: [float("inf"), float("-inf")] for col in features}

    def issue(target, code, path, **details):
        target.append({"code": code, "path": str(path), **details})

    label_files = sorted(label_root.glob(spec["label_glob"]))
    for path in label_files:
        try:
            match = re.fullmatch(spec["label_file_pattern"], path.name)
            if match is None:
                raise ValueError("Unrecognized label filename")
            subject = spec["subject_format"].format(subject=int(match["subject"]))
            raw = path.read_bytes()
            source_hashes[path] = sha(raw)
            frame = pd.read_excel(io.BytesIO(raw))
            required = [columns[key] for key in ["task", "trial", "onset", "impact"]]
            if not set(required) <= set(frame.columns):
                raise ValueError(f"Missing label columns: {set(required) - set(frame.columns)}")
            for col in spec["label_forward_fill_columns"]:
                if col != columns["task"]:
                    raise ValueError("Only task column may be forward-filled by this reader")
                frame[col] = frame[col].ffill()
            for idx, row in frame.iterrows():
                try:
                    task = re.search(spec["label_task_pattern"], str(row[columns["task"]]))
                    if task is None:
                        raise ValueError("Unrecognized task label")
                    key = subject, int(task["task"]), parse_integer(row[columns["trial"]])
                    if key in labels:
                        raise ValueError(f"Duplicate label key: {key}")
                    labels[key] = (
                        parse_integer(row[columns["onset"]]),
                        parse_integer(row[columns["impact"]]),
                    )
                except (ValueError, TypeError) as exc:
                    issue(
                        errors, "invalid_label_row", path, excel_row=int(idx) + 2, detail=str(exc)
                    )
        except Exception as exc:
            issue(errors, "label_file_error", path, detail=str(exc))

    files = sorted(
        sensor_root.glob(spec["sensor_glob"]), key=lambda p: p.relative_to(sensor_root).as_posix()
    )
    content_seen = {}
    expected_dt = 1 / spec["sample_rate_hz"]
    width = derived["datasets"][dataset_name]["window_samples"]
    post = derived["datasets"][dataset_name]["postimpact_samples"]
    for position, path in enumerate(files):
        try:
            match = re.fullmatch(spec["file_pattern"], path.name)
            if match is None:
                raise ValueError("Unrecognized sensor filename")
            subject = spec["subject_format"].format(subject=int(match["subject"]))
            task, trial = int(match["task"]), int(match["trial"])
            key = subject, task, trial
            if path.parent.name != subject:
                issue(errors, "subject_folder_mismatch", path, subject=subject)
            if key in trial_keys:
                issue(errors, "duplicate_trial_key", path, key=key)
            trial_keys.add(key)
            label = task_class(task, spec["task_classes"], config["classes"])
            raw = path.read_bytes()
            digest = sha(raw)
            source_hashes[path] = digest
            if digest in content_seen:
                issue(errors, "duplicate_file_content", path, other_file=content_seen[digest])
            content_seen[digest] = str(path)
            frame = pd.read_csv(io.BytesIO(raw))
            required = [columns["time"], columns["frame"]] + features
            if not set(required) <= set(frame.columns):
                raise ValueError(f"Missing sensor columns: {set(required) - set(frame.columns)}")
            # Current KFall CSV is numeric throughout; inspect additional Euler columns too.
            values = frame.to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite or missing sensor values")
            ts = frame[columns["time"]].to_numpy(dtype=np.float64)
            fc = frame[columns["frame"]].to_numpy(dtype=np.float64)
            if len(frame) < width:
                raise ValueError("Record shorter than one window")
            if not np.all(fc == np.floor(fc)) or not np.all(np.diff(fc) == 1):
                issue(errors, "noninteger_duplicate_or_missing_frame", path)
            deltas = np.diff(ts)
            if not np.all(deltas > 0):
                issue(errors, "time_not_increasing", path)
            if not np.allclose(
                deltas, expected_dt, rtol=0, atol=spec["time_interval_tolerance_seconds"]
            ):
                issue(
                    errors,
                    "sample_interval_mismatch",
                    path,
                    min_dt=float(deltas.min()),
                    max_dt=float(deltas.max()),
                )
            onset_row = impact_row = onset_frame = impact_frame = None
            post_missing = 0
            if label == config["classes"]["positive"]:
                if key not in labels:
                    raise ValueError(f"Missing fall label: {key}")
                used_labels.add(key)
                onset_frame, impact_frame = labels[key]
                oi, ii = np.flatnonzero(fc == onset_frame), np.flatnonzero(fc == impact_frame)
                if len(oi) != 1 or len(ii) != 1:
                    raise ValueError("Onset or impact frame has no unique match")
                onset_row, impact_row = int(oi[0]), int(ii[0])
                if onset_row > impact_row:
                    raise ValueError("Onset occurs after impact")
                post_missing = max(0, impact_row + post + 1 - len(frame))
                if post_missing:
                    issue(warnings, "short_postimpact_record", path, missing_samples=post_missing)
                if min(len(frame), impact_row + post + 1) < width:
                    issue(errors, "usable_fall_record_too_short", path)
            elif key in labels:
                issue(errors, "fall_label_for_adl", path, key=key)
            for col in features:
                bounds[col][0] = min(bounds[col][0], float(frame[col].min()))
                bounds[col][1] = max(bounds[col][1], float(frame[col].max()))
            inventory.append(
                {
                    "dataset": dataset_name,
                    "subject": subject,
                    "task": task,
                    "trial": trial,
                    "trial_id": path.stem,
                    "trial_class": label,
                    "relative_path": path.relative_to(sensor_root).as_posix(),
                    "rows": len(frame),
                    "duration_seconds": float(ts[-1] - ts[0]),
                    "median_dt": float(np.median(deltas)),
                    "onset_frame": onset_frame,
                    "impact_frame": impact_frame,
                    "onset_row": onset_row,
                    "impact_row": impact_row,
                    "postimpact_missing": post_missing,
                    "content_sha256": digest,
                }
            )
        except Exception as exc:
            issue(errors, "sensor_file_error", path, detail=str(exc))
        if (position + 1) % progress_every == 0:
            print(f"Inspected {position + 1}/{len(files)} sensor files", flush=True)
    for key in labels.keys() - used_labels:
        issue(errors, "label_without_matching_trial", label_root, key=key)
    if not files or not label_files:
        issue(errors, "empty_sensor_or_label_directory", sensor_root)
    for path, expected in source_hashes.items():
        if sha(path.read_bytes()) != expected:
            issue(errors, "source_changed_during_audit", path)
    manifest = [
        {"path": str(path.relative_to(root).as_posix()), "sha256": digest}
        for path, digest in sorted(source_hashes.items())
    ]
    actual = {
        "trials": len(inventory),
        "fall_trials": sum(r["trial_class"] == config["classes"]["positive"] for r in inventory),
        "subjects": len({r["subject"] for r in inventory}),
    }
    for name, value in actual.items():
        if value != spec["audit_reference"][name]:
            issue(
                errors,
                "reference_count_mismatch",
                sensor_root,
                field=name,
                actual=value,
                reference=spec["audit_reference"][name],
            )
    result = {
        "status": "passed" if not errors else "failed",
        "dataset": dataset_name,
        "sensor_files": len(files),
        "label_files": len(label_files),
        "label_rows": len(labels),
        **actual,
        "adl_trials": len(inventory) - actual["fall_trials"],
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "source_unchanged_during_audit": not any(
            x["code"] == "source_changed_during_audit" for x in errors
        ),
        "data_content_id": sha(json.dumps(manifest, sort_keys=True).encode()),
        "sensor_ranges": {
            key: value if np.isfinite(value).all() else None for key, value in bounds.items()
        },
        "unit_verification": "units follow supplied specification; no independent physical calibration",
        "window_generation_started": False,
        "training_started": False,
    }
    return result, inventory, manifest


def boundary_checks(derived):
    """Self-test layout() labeling and endpoint rules on synthetic edge cases."""
    width, threshold = derived["window_samples"], derived["fall_min_samples"]
    results = []
    for overlap in [threshold - 1, threshold, min(width, threshold + 1)]:
        starts, ends, y, stop = layout(
            width,
            width - overlap,
            width - 1,
            width,
            derived["stride_samples"],
            derived["postimpact_samples"],
            threshold,
        )
        if len(y) != 1 or bool(y[0]) != (overlap >= threshold):
            raise ValueError("Fall overlap boundary failed")
        results.append({"overlap": overlap, "positive": bool(y[0])})
    if len(
        layout(
            width - 1,
            None,
            None,
            width,
            derived["stride_samples"],
            derived["postimpact_samples"],
            threshold,
        )[0]
    ):
        raise ValueError("Incomplete tail was padded")
    if layout(
        width * 2,
        None,
        None,
        width,
        derived["stride_samples"],
        derived["postimpact_samples"],
        threshold,
    )[2].any():
        raise ValueError("ADL window labeled positive")
    impact = width * 2
    starts, ends, y, stop = layout(
        impact + derived["postimpact_samples"] + width,
        width,
        impact,
        width,
        derived["stride_samples"],
        derived["postimpact_samples"],
        threshold,
    )
    if stop != impact + derived["postimpact_samples"] + 1 or np.any(ends > stop):
        raise ValueError("Inclusive endpoint failed")
    short_stop = impact + derived["postimpact_samples"]
    if (
        layout(
            short_stop,
            width,
            impact,
            width,
            derived["stride_samples"],
            derived["postimpact_samples"],
            threshold,
        )[3]
        != short_stop
    ):
        raise ValueError("Short postimpact record was extended")
    return {
        "overlap_cases": results,
        "drop_short_tail": True,
        "adl_all_negative": True,
        "inclusive_postimpact_endpoint": True,
        "short_record_not_padded": True,
    }


def merge(a, b):
    """Combine two (count, mean, M2) moment tuples."""
    if a[0] == 0:
        return b
    n = a[0] + b[0]
    delta = b[1] - a[1]
    return n, a[1] + delta * b[0] / n, a[2] + b[2] + delta**2 * a[0] * b[0] / n


def moments(batch):
    """Return per-channel (count, mean, M2) for a batch of windows."""
    flat = batch.reshape(-1, batch.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    return len(flat), mean, ((flat - mean) ** 2).sum(axis=0)


def _generate_windows(config, derived, audit_summary, inventory_records, manifest, out, args):
    """Write windows, index, trials, splits and per-fold normalization.

    Labels and normalized training statistics are re-verified; returns the summary.
    """
    dataset = audit_summary["dataset"]
    spec = config["datasets"][dataset]
    rules = derived["datasets"][dataset]
    root = Path(derived["project_root"])
    experiment = config["experiments"]["enabled"][0]
    definition = config["experiments"]["definitions"][experiment]
    profile = (
        definition.get("prepared_features", "six_axis")
        if experiment != "0"
        else definition["student"]["features"]
    )
    features = spec["feature_sets"][profile]
    norm_rules = config["preprocessing"]["normalization"]
    classes = config["classes"]["names"]
    positive = derived["positive_class_index"]
    negative = classes.index(config["classes"]["negative"])
    boundaries = boundary_checks(rules)
    for record in manifest:
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root) or digest(path) != record["sha256"]:
            raise ValueError("Source changed since audit: " + str(path))
    inventory = pd.DataFrame(inventory_records).sort_values("relative_path").reset_index(drop=True)
    if len(inventory) != audit_summary["trials"] or inventory.trial_id.nunique() != len(inventory):
        raise ValueError("Invalid audited trial inventory")
    layouts = []
    for row in inventory.itertuples():
        fall = row.trial_class == config["classes"]["positive"]
        layouts.append(
            layout(
                int(row.rows),
                int(row.onset_row) if fall else None,
                int(row.impact_row) if fall else None,
                rules["window_samples"],
                rules["stride_samples"],
                rules["postimpact_samples"],
                rules["fall_min_samples"],
            )
        )
    total = sum(len(x[0]) for x in layouts)
    total_positive = sum(int(x[2].sum()) for x in layouts)
    for actual, key in [(total, "windows"), (total_positive, "fall_windows")]:
        if actual != spec["audit_reference"][key]:
            raise ValueError(f"{key}: actual {actual}, reference {spec['audit_reference'][key]}")
    width = rules["window_samples"]
    shape = (total, width, len(features))
    data = np.lib.format.open_memmap(
        out / "windows.npy", mode="w+", dtype=norm_rules["storage_dtype"], shape=shape
    )
    subject = np.empty(total, dtype=f"<U{max(map(len, inventory.subject))}")
    id_width = (
        len(dataset)
        + int(inventory.trial_id.str.len().max())
        + 2 * len(str(int(inventory.rows.max())))
        + 3
    )
    window_ids = np.empty(total, dtype=f"<U{id_width}")
    tid_array = np.empty(total, dtype=np.int32)
    starts_array = np.empty(total, dtype=np.int32)
    ends_array = np.empty(total, dtype=np.int32)
    labels = np.empty(total, dtype=np.uint8)
    source_map = {r["path"]: r["sha256"] for r in manifest}
    subject_stats = {}
    offset = 0
    with (out / "windows.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "window_index",
                "window_id",
                "subject",
                "trial_index",
                "trial_id",
                "start_row",
                "end_row_exclusive",
                "label",
                "trial_label",
            ]
        )
        for tid, (row, item) in enumerate(zip(inventory.itertuples(), layouts)):
            path = root / spec["sensor_path"] / row.relative_path
            if (
                digest(path) != row.content_sha256
                or row.content_sha256 != source_map[path.relative_to(root).as_posix()]
            ):
                raise ValueError(f"Inventory/source hash mismatch: {path}")
            frame = pd.read_csv(path)
            starts, ends, fall_mask, stop = item
            trial_label = classes.index(row.trial_class)
            if len(frame) != int(row.rows):
                raise ValueError("Inventory sample count mismatch")
            if trial_label == positive:
                fc = frame[spec["columns"]["frame"]].to_numpy()
                if (
                    fc[int(row.onset_row)] != row.onset_frame
                    or fc[int(row.impact_row)] != row.impact_frame
                ):
                    raise ValueError("Inventory label/frame mismatch")
            sample_truth = np.zeros(stop, dtype=np.uint8)
            if trial_label == positive:
                sample_truth[int(row.onset_row) :] = 1
            cumulative = np.r_[0, np.cumsum(sample_truth)]
            independent = cumulative[ends] - cumulative[starts] >= rules["fall_min_samples"]
            if not np.array_equal(independent, fall_mask):
                raise ValueError("Window labels differ from per-sample mask")
            values = _feature_matrix(frame, features, spec)[:stop]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite features")
            count = len(starts)
            sl = slice(offset, offset + count)
            subject[sl], tid_array[sl], starts_array[sl], ends_array[sl] = (
                row.subject,
                tid,
                starts,
                ends,
            )
            labels[sl] = np.where(fall_mask, positive, negative)
            for begin in range(0, count, args.batch_windows):
                positions = starts[begin : begin + args.batch_windows]
                batch = values[positions[:, None] + np.arange(width)[None, :]].astype(
                    norm_rules["storage_dtype"]
                )
                data[offset + begin : offset + begin + len(batch)] = batch
                empty = (0, np.zeros(len(features)), np.zeros(len(features)))
                subject_stats[row.subject] = merge(
                    subject_stats.get(row.subject, empty), moments(batch)
                )
            for local, (start, end, is_fall) in enumerate(zip(starts, ends, fall_mask)):
                wid = f"{dataset}|{row.trial_id}|{int(start)}:{int(end)}"
                window_ids[offset + local] = wid
                if window_ids[offset + local] != wid:
                    raise ValueError("Window ID truncated")
                writer.writerow(
                    [
                        offset + local,
                        wid,
                        row.subject,
                        tid,
                        row.trial_id,
                        int(start),
                        int(end),
                        positive if is_fall else negative,
                        trial_label,
                    ]
                )
            if count and not np.array_equal(
                data[offset], values[starts[0] : ends[0]].astype(norm_rules["storage_dtype"])
            ):
                raise ValueError("Stored feature/time axis mismatch")
            offset += count
            if (tid + 1) % args.progress_every == 0:
                print(f"Windowed {tid + 1}/{len(inventory)} trials; {offset} windows", flush=True)
    data.flush()
    if len(np.unique(window_ids)) != total:
        raise ValueError("Duplicate window IDs")
    np.savez_compressed(
        out / "window_index.npz",
        subject=subject,
        trial_index=tid_array,
        start_row=starts_array,
        end_row_exclusive=ends_array,
        label=labels,
        window_id=window_ids,
    )
    inventory.to_csv(out / "trials.csv", index=False, encoding="utf-8-sig")
    split_config = config["reproducibility"]["split"]
    gkf = GroupKFold(n_splits=split_config["n_splits"], shuffle=split_config["shuffle"])
    truth = np.asarray([classes.index(x) for x in inventory.trial_class], dtype=np.uint8)
    folds, norms, evaluated = [], [], []
    for fold, (available, test) in enumerate(gkf.split(labels, labels, subject)):
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=config["reproducibility"]["validation"]["fraction"],
            random_state=config["reproducibility"]["base_seed"] + fold,
        )
        tr, val = next(gss.split(available, labels[available], subject[available]))
        parts = {"train": available[tr], "validation": available[val], "test": test}
        names = {part: sorted(set(subject[ids])) for part, ids in parts.items()}
        if any(
            set(names[a]) & set(names[b])
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
        ):
            raise ValueError("Subject leakage")
        evaluated.extend(names["test"])
        counts = {}
        for part, ids in parts.items():
            tids = np.unique(tid_array[ids])
            if set(labels[ids]) != {positive, negative} or set(truth[tids]) != {positive, negative}:
                raise ValueError(f"Missing class: fold {fold} {part}")
            counts[part] = {
                "subjects": len(names[part]),
                "trials": len(tids),
                "fall_trials": int((truth[tids] == positive).sum()),
                "windows": len(ids),
                "fall_windows": int((labels[ids] == positive).sum()),
            }
        stat = (0, np.zeros(len(features)), np.zeros(len(features)))
        for sid in names["train"]:
            stat = merge(stat, subject_stats[sid])
        std = np.sqrt(stat[2] / (stat[0] - norm_rules["std_ddof"]))
        small = std < norm_rules["minimum_std"]
        scale = np.where(small, norm_rules["small_std_scale"], std)
        norms.append(
            {
                "fold": fold,
                "training_subjects": names["train"],
                "training_windows": counts["train"]["windows"],
                "sample_occurrences": stat[0],
                "mean": stat[1].tolist(),
                "std": std.tolist(),
                "scale": scale.tolist(),
                "small_std_features": [name for name, flag in zip(features, small) if flag],
            }
        )
        folds.append(
            {
                "fold": fold,
                "validation_seed": config["reproducibility"]["base_seed"] + fold,
                "subjects": names,
                "counts": counts,
            }
        )
    if sorted(evaluated) != sorted(set(subject)):
        raise ValueError("Each subject must be evaluated exactly once")
    write_json(out / "splits.json", {"sample_unit": split_config["sample_unit"], "folds": folds})
    write_json(
        out / "normalization.json", {"features": features, "rules": norm_rules, "folds": norms}
    )
    verification = []
    for norm in norms:
        ids = np.flatnonzero(np.isin(subject, norm["training_subjects"]))
        mean, scale = np.asarray(norm["mean"]), np.asarray(norm["scale"])
        n, sum_z, sum_z2 = 0, np.zeros(len(features)), np.zeros(len(features))
        for begin in range(0, len(ids), args.batch_windows):
            raw = data[ids[begin : begin + args.batch_windows]].astype(np.float64)
            z = ((raw - mean) / scale).astype(norm_rules["output_dtype"]).astype(np.float64)
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite normalized features")
            flat = z.reshape(-1, len(features))
            n += len(flat)
            sum_z += flat.sum(axis=0)
            sum_z2 += (flat**2).sum(axis=0)
        observed_mean = sum_z / n
        observed_std = np.sqrt(
            np.maximum(0, (sum_z2 - n * observed_mean**2) / (n - norm_rules["std_ddof"]))
        )
        target = np.where(np.asarray(norm["std"]) < norm_rules["minimum_std"], 0, 1)
        if not np.allclose(
            observed_mean, 0, rtol=0, atol=args.normalization_atol
        ) or not np.allclose(observed_std, target, rtol=0, atol=args.normalization_atol):
            raise ValueError(f"Normalized training statistics failed: fold {norm['fold']}")
        verification.append(
            {
                "fold": norm["fold"],
                "mean": observed_mean.tolist(),
                "std": observed_std.tolist(),
                "passed": True,
            }
        )
        print(f"Fold {norm['fold']}: training normalization verified", flush=True)
    for record in manifest:
        if digest(root / record["path"]) != record["sha256"]:
            raise ValueError("Raw source changed while preparing data")
    return {
        "status": "passed",
        "dataset": dataset,
        "features": features,
        "shape": list(shape),
        "window_count": total,
        "fall_windows": total_positive,
        "trial_count": len(inventory),
        "subject_count": len(set(subject)),
        "storage_dtype": norm_rules["storage_dtype"],
        "normalized_dtype": norm_rules["output_dtype"],
        "data_content_id": audit_summary["data_content_id"],
        "effective_config": config,
        "code_sha256": digest(__file__),
        "windows_sha256": digest(out / "windows.npy"),
        "index_sha256": digest(out / "window_index.npz"),
        "split_id": digest(out / "splits.json"),
        "normalization_id": digest(out / "normalization.json"),
        "checks": {
            "boundaries": boundaries,
            "all_labels_independently_verified": True,
            "unique_window_ids": True,
            "source_unchanged": True,
            "subject_leakage": False,
            "all_parts_have_both_classes": True,
            "training_normalization": verification,
        },
        "training_started": False,
    }


def _derived_rules(config, root):
    """Validate supported rules before reading or writing any dataset."""
    spec = config["datasets"]["kfall"]
    rules = config["preprocessing"]
    policies = [
        (rules["onset_inclusive"], True),
        (rules["postimpact_endpoint_inclusive"], True),
        (rules["incomplete_window"], "drop_without_padding"),
        (rules["short_postimpact_record"], "use_available_and_record"),
        (rules["invalid_record"], "stop_and_report"),
        (rules["join_trials"], False),
        (config["reproducibility"]["split"]["method"], "GroupKFold"),
        (config["reproducibility"]["split"]["shuffle"], False),
        (config["reproducibility"]["validation"]["method"], "GroupShuffleSplit"),
        (config["reproducibility"]["split"]["group"], "subject"),
        (rules["normalization"]["fit_source"], "training_windows"),
        (rules["normalization"]["overlap_occurrences"], "count_each_window"),
        (rules["normalization"]["storage_dtype"], "float32"),
        (rules["normalization"]["output_dtype"], "float32"),
        (rules["normalization"]["statistics_dtype"], "float64"),
    ]
    if any(actual != expected for actual, expected in policies):
        raise ValueError("Unsupported preprocessing/split rule")
    if not 0 < config["reproducibility"]["validation"]["fraction"] < 1:
        raise ValueError("Invalid validation fraction")
    if config["classes"]["names"] != ["ADL", "FALL"]:
        raise ValueError("Current KFall preparation requires ADL/FALL class order")

    def samples(seconds):
        """Convert seconds to an exact whole number of samples."""
        value = Decimal(str(seconds)) * Decimal(str(spec["sample_rate_hz"]))
        if not value.is_finite() or value < 0 or value != int(value):
            raise ValueError("Durations must correspond to whole samples")
        return int(value)

    width = samples(rules["window_seconds"])
    stride = samples(rules["stride_seconds"])
    overlap = Decimal(str(rules["fall_overlap_fraction"])) * width
    if min(width, stride) <= 0 or not 0 < overlap <= width or overlap != int(overlap):
        raise ValueError("Invalid window/stride/overlap")
    derived = {
        "window_samples": width,
        "stride_samples": stride,
        "postimpact_samples": samples(rules["postimpact_seconds"]),
        "fall_min_samples": int(overlap),
    }
    for key in ["sensor_path", "label_path"]:
        if not (root / spec[key]).resolve().is_relative_to(root):
            raise ValueError("Raw input must stay within the project")
    return {"project_root": str(root), "positive_class_index": 1, "datasets": {"kfall": derived}}


def verify_sources(directory, root):
    """Require exactly the same raw files and contents when reusing preparation."""
    directory, root = Path(directory), Path(root).resolve()
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    spec = summary["effective_config"]["datasets"]["kfall"]
    manifest = json.loads((directory / "source_manifest.json").read_text(encoding="utf-8"))
    actual_paths = set()
    for key, pattern in [("sensor_path", "sensor_glob"), ("label_path", "label_glob")]:
        actual_paths.update(
            p.relative_to(root).as_posix()
            for p in (root / spec[key]).glob(spec[pattern])
            if p.is_file()
        )
    if actual_paths != {record["path"] for record in manifest}:
        raise ValueError("Raw file inventory changed; prepare into a new directory")
    for record in manifest:
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root) or file_hash(path) != record["sha256"]:
            raise ValueError("Raw source changed: " + record["path"])


def prepare(config, output_dir, project_root=None):
    """Explicit raw preparation; publish only after all checks pass, never train."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
    out = Path(output_dir).resolve()
    allowed = (root / "src/results/preprocessing").resolve()
    if not out.is_relative_to(allowed) or out == allowed:
        raise ValueError("Prepared output must be a child of src/results/preprocessing")
    derived = _derived_rules(config, root)
    args = SimpleNamespace(**config["preparation"])
    if min(args.batch_windows, args.progress_every) <= 0 or not 0 < args.normalization_atol < 1:
        raise ValueError("Invalid preparation batch/progress/tolerance")
    if out.exists():
        dataset = load(out, config)
        verify_sources(out, root)
        return {
            "status": "passed",
            "reused": True,
            "prepared_dir": str(out),
            "windows": len(dataset.windows),
            "training_started": False,
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    attempt = out.with_name(out.name + ".building_" + uuid.uuid4().hex[:8])
    attempt.mkdir()
    try:
        audit, inventory, manifest = _audit_sources(
            root, "kfall", config, derived, args.progress_every
        )
        write_json(attempt / "source_audit.json", audit)
        if audit["status"] != "passed":
            raise ValueError(
                "Raw source audit failed: " + json.dumps(audit["errors"][:5], ensure_ascii=False)
            )
        write_json(attempt / "source_manifest.json", manifest)
        summary = _generate_windows(config, derived, audit, inventory, manifest, attempt, args)
        summary.update(
            trials_sha256=file_hash(attempt / "trials.csv"),
            source_manifest_sha256=file_hash(attempt / "source_manifest.json"),
            preparation_code_sha256=file_hash(__file__),
            completed_at=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        )
        write_json(attempt / "summary.json", summary)
        load(attempt, config)
        verify_sources(attempt, root)
        if out.exists():
            raise FileExistsError("Another preparation already published this directory")
        attempt.rename(out)
        return {
            "status": "passed",
            "reused": False,
            "prepared_dir": str(out),
            "windows": summary["window_count"],
            "fall_windows": summary["fall_windows"],
            "trials": summary["trial_count"],
            "subjects": summary["subject_count"],
            "training_started": False,
        }
    except BaseException as error:
        write_json(
            attempt / "failure.json",
            {"status": "failed", "error": str(error), "training_started": False},
        )
        (attempt / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
