"""SisFall six-axis windows; immutable raw windows and batch-time normalization."""

import hashlib
import importlib.util
import io
import json
import re
import uuid
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from sklearn.model_selection import GroupShuffleSplit

from .kfall import KFallDataset, _compute_statistics, file_hash, layout

FEATURES = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"]
PATTERN = re.compile(r"([DF]\d{2})_(S[AE]\d{2})_R\d{2}\.txt")
ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    """Write indented UTF-8 JSON, rejecting NaN and infinity."""
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def read_sensor(path):
    """Read a raw 200 Hz SisFall text file as a (rows, 9) matrix of raw sensor counts."""
    # Some original files end in a whitespace-only row. It is not a sample.
    text = Path(path).read_text(encoding="utf-8-sig").strip().replace(";", "")
    x = np.loadtxt(io.StringIO(text), delimiter=",", ndmin=2)
    if x.ndim != 2 or x.shape[1] != 9 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid SisFall sensor matrix: " + str(path))
    return x


def aligned_bounds(labels):
    """Map the 200 Hz label-2 interval to 100 Hz (onset, impact) sample indices."""
    rows = np.flatnonzero(np.asarray(labels) == 2)
    if not len(rows) or np.any(np.diff(rows) != 1):
        raise ValueError("Fall trial needs one nonempty contiguous label-2 interval")
    # Output j occurs at original index 2*j. Retain output times inside label 2.
    onset, impact = (int(rows[0]) + 1) // 2, int(rows[-1]) // 2
    if impact < onset:
        raise ValueError("Fall interval disappears at 100Hz")
    return onset, impact


def converted_sensor(x):
    """Scale the first six channels to g and deg/s, then resample 200 Hz to 100 Hz."""
    physical = x[:, :6] * np.asarray([32 / 8192] * 3 + [4000 / 65536] * 3)
    return resample_poly(physical, 1, 2, axis=0, window=("kaiser", 5.0), padtype="constant")


def verify_sources(directory):
    """Raise if any source file listed in the manifest changed."""
    manifest = json.loads((Path(directory) / "source_manifest.json").read_text(encoding="utf-8"))
    for row in manifest:
        path = (ROOT / row["path"]).resolve()
        if not path.is_relative_to(ROOT) or file_hash(path) != row["sha256"]:
            raise ValueError("SisFall source changed: " + row["path"])


class SisFallDataset(KFallDataset):
    """Reuse the established view/statistics/batch contract, with SisFall identities."""

    def __init__(self, directory, config=None):
        self.directory = Path(directory).resolve()
        read = lambda name: json.loads((self.directory / name).read_text(encoding="utf-8"))
        self.summary = read("summary.json")
        if self.summary["status"] != "passed" or self.summary["dataset"] != "sisfall":
            raise ValueError("Verified SisFall preparation required")
        for name, sha in self.summary["files"].items():
            if file_hash(self.directory / name) != sha:
                raise ValueError("SisFall prepared file changed: " + name)
        if self.summary["preparation_code_sha256"] != file_hash(__file__):
            raise ValueError("SisFall preparation code changed; use a new prepared directory")
        if config is not None:
            for key in ["sisfall", "preprocessing", "classes"]:
                if config[key] != self.summary["effective_config"][key]:
                    raise ValueError("SisFall preparation protocol differs: " + key)
            if (
                config["reproducibility"]["base_seed"]
                != self.summary["effective_config"]["reproducibility"]["base_seed"]
            ):
                raise ValueError("SisFall split seed differs")
        self.windows = np.load(self.directory / "windows.npy", mmap_mode="r")
        with np.load(self.directory / "window_index.npz", allow_pickle=False) as data:
            self.index = {key: data[key] for key in data.files}
        self.splits, self.normalization = read("splits.json"), read("normalization.json")
        self.features, self.classes = FEATURES, self.summary["effective_config"]["classes"]["names"]
        self.trial_truth = np.asarray([r["label"] for r in read("trials.json")], dtype=np.int8)
        if (
            self.windows.shape != (len(self.index["label"]), 50, 6)
            or len(np.unique(self.index["window_id"])) != len(self.windows)
            or not np.isin(self.index["label"], [0, 1]).all()
        ):
            raise ValueError("SisFall window/index dimensions or labels differ")


def load_prepared(directory, config=None, reader_source=None):
    """Read an older preparation using its pinned, preserved preprocessing source."""
    if reader_source is None:
        return SisFallDataset(directory, config)
    source = Path(reader_source).resolve()
    if not source.is_relative_to(ROOT / "src/results"):
        raise ValueError("Historical SisFall reader must be a preserved project result source")
    summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
    if file_hash(source) != summary["preparation_code_sha256"]:
        raise ValueError("Historical SisFall reader does not match preparation source")
    specification = importlib.util.spec_from_file_location(
        "preprocessing._preserved_sisfall_reader", source
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.SisFallDataset(directory, config)


def select_trials(raw_root, exclusions):
    """Apply explicit relative paths, so SE15 namesakes remain selected."""
    if len(exclusions) != len(set(exclusions)):
        raise ValueError("Duplicate SisFall exclusion paths")
    raw = sorted(p for p in Path(raw_root).rglob("*.txt") if PATTERN.fullmatch(p.name))
    by_relative = {p.relative_to(raw_root).as_posix(): p for p in raw}
    if not set(exclusions) <= set(by_relative):
        raise ValueError("Requested exclusion is not an existing sensor trial")
    selected = [p for key, p in by_relative.items() if key not in exclusions]
    excluded = [
        {
            "file": key,
            "sha256": file_hash(by_relative[key]),
            "reason": "user-approved exclusion of ambiguous subject filename, 2026-10-15",
        }
        for key in sorted(exclusions)
    ]
    return selected, excluded


def prepare(config, directory):
    """Prepare or reuse SisFall (N, 50, 6) windows with one subject-disjoint
    train/validation split (no test part) and training-only normalization.
    """
    out = Path(directory).resolve()
    if not out.is_relative_to(ROOT / "src/results/preprocessing"):
        raise ValueError("SisFall preparation must remain in project preprocessing results")
    if out.exists():
        data = SisFallDataset(out, config)
        verify_sources(out)
        return data.summary
    spec = config["sisfall"]
    if (
        spec["resampling"] != "polyphase_kaiser5_constant_ceil_onset_floor_impact"
        or spec["subject_source"] != "directory"
        or spec["adl_policy"] != "all_zero_record_label_discrepancies"
    ):
        raise ValueError("Unsupported SisFall protocol")
    raw_root, label_root = ROOT / spec["sensor_path"], ROOT / spec["label_path"]
    raw, exclusions = select_trials(raw_root, spec.get("excluded_trials", []))
    if not raw:
        raise ValueError("No SisFall sensor trials")
    attempt = out.with_name(out.name + ".building_" + uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True)
    manifest, trials, warnings, contents = [], [], [], {}
    try:
        for exclusion in exclusions:
            path = raw_root / exclusion["file"]
            manifest.append(
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "sha256": exclusion["sha256"],
                    "role": "excluded_sensor",
                }
            )
            label = label_root / exclusion["file"]
            if label.exists():
                manifest.append(
                    {
                        "path": label.relative_to(ROOT).as_posix(),
                        "sha256": file_hash(label),
                        "role": "excluded_label",
                    }
                )
        for i, path in enumerate(raw):
            relative = path.relative_to(raw_root).as_posix()
            match = PATTERN.fullmatch(path.name)
            subject, is_fall = path.parent.name, match[1].startswith("F")
            if not re.fullmatch(r"S[AE]\d{2}", subject):
                raise ValueError("Unknown subject directory: " + subject)
            x = read_sensor(path)
            value_hash = hashlib.sha256(x.tobytes()).hexdigest()
            if value_hash in contents and contents[value_hash]["subject"] != subject:
                raise ValueError(
                    "Identical sensor content across subjects: "
                    + relative
                    + " / "
                    + contents[value_hash]["file"]
                )
            contents[value_hash] = {"subject": subject, "file": relative}
            manifest.append({"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path)})
            if match[2] != subject:
                warnings.append(
                    {
                        "file": relative,
                        "issue": "filename_subject_differs",
                        "filename_subject": match[2],
                        "used_subject": subject,
                    }
                )
            label_path = label_root / relative
            onset = impact = None
            if label_path.exists():
                labels = np.loadtxt(label_path, ndmin=1)
                manifest.append(
                    {
                        "path": label_path.relative_to(ROOT).as_posix(),
                        "sha256": file_hash(label_path),
                    }
                )
                if labels.ndim != 1 or not np.isin(labels, [0, 1, 2]).all():
                    raise ValueError("Invalid label values/shape: " + relative)
                if len(labels) != len(x):
                    if is_fall:
                        raise ValueError("Fall sensor/label length differs: " + relative)
                    warnings.append(
                        {
                            "file": relative,
                            "issue": "adl_label_length_differs",
                            "sensor_rows": len(x),
                            "label_rows": len(labels),
                            "action": "ADL all zero per instruction",
                        }
                    )
                if is_fall:
                    onset, impact = aligned_bounds(labels)
                elif np.any(labels == 2):
                    warnings.append(
                        {
                            "file": relative,
                            "issue": "adl_contains_enhanced_2",
                            "action": "ADL all zero per instruction",
                        }
                    )
            elif is_fall:
                raise ValueError("Missing fall temporal label: " + relative)
            else:
                warnings.append(
                    {
                        "file": relative,
                        "issue": "missing_adl_label",
                        "action": "ADL all zero per instruction",
                    }
                )
            starts, ends, labels100, stop = layout((len(x) + 1) // 2, onset, impact)
            if not len(starts):
                raise ValueError("Trial has no complete window: " + relative)
            trials.append(
                {
                    "trial_id": "sisfall/" + relative,
                    "file": relative,
                    "subject": subject,
                    "label": int(is_fall),
                    "rows_200hz": len(x),
                    "rows_100hz": (len(x) + 1) // 2,
                    "onset_100hz": onset,
                    "impact_100hz": impact,
                    "stop_100hz": stop,
                    "windows": len(starts),
                    "fall_windows": int(labels100.sum()),
                    "sensor_content_sha256": value_hash,
                }
            )
            if (i + 1) % 500 == 0:
                print(f"SisFall read {i + 1}/{len(raw)}", flush=True)
        expected_labels = {
            r["path"]
            for r in manifest
            if r["path"].startswith(label_root.relative_to(ROOT).as_posix() + "/")
        }
        extra_labels = [
            p
            for p in label_root.rglob("*.txt")
            if PATTERN.fullmatch(p.name) and p.relative_to(ROOT).as_posix() not in expected_labels
        ]
        if extra_labels:
            raise ValueError("Temporal labels without a matching sensor: " + str(extra_labels[:5]))
        count = sum(t["windows"] for t in trials)
        data = np.lib.format.open_memmap(
            attempt / "windows.npy", mode="w+", dtype=np.float32, shape=(count, 50, 6)
        )
        index = {
            "window_id": np.empty(count, dtype="U120"),
            "label": np.empty(count, dtype=np.int8),
            "subject": np.empty(count, dtype="U4"),
            "trial_index": np.empty(count, dtype=np.int32),
            "start_row": np.empty(count, dtype=np.int32),
        }
        offset = 0
        for i, (path, trial) in enumerate(zip(raw, trials)):
            x = converted_sensor(read_sensor(path))
            starts, ends, positive, stop = layout(
                len(x), trial["onset_100hz"], trial["impact_100hz"]
            )
            if len(starts) != trial["windows"] or stop != trial["stop_100hz"]:
                raise ValueError("Resampling/window layout differs from inventory")
            n = len(starts)
            data[offset : offset + n] = x[starts[:, None] + np.arange(50)[None, :]]
            index["window_id"][offset : offset + n] = [
                trial["trial_id"] + f"/w{s:07d}" for s in starts
            ]
            index["label"][offset : offset + n] = positive
            index["subject"][offset : offset + n] = trial["subject"]
            index["trial_index"][offset : offset + n] = i
            index["start_row"][offset : offset + n] = starts
            offset += n
            if (i + 1) % 500 == 0:
                print(f"SisFall windows {i + 1}/{len(raw)} | {offset}/{count}", flush=True)
        data.flush()
        np.savez_compressed(attempt / "window_index.npz", **index)
        available = np.arange(count)
        split = GroupShuffleSplit(
            n_splits=1, test_size=0.15, random_state=config["reproducibility"]["base_seed"]
        )
        train, validation = next(split.split(available, index["label"], index["subject"]))
        names = {
            part: sorted(set(index["subject"][ids]))
            for part, ids in [("train", train), ("validation", validation)]
        }
        names["test"] = []
        if set(names["train"]) & set(names["validation"]):
            raise ValueError("SisFall subject leakage")
        for ids in [train, validation]:
            if set(index["label"][ids]) != {0, 1}:
                raise ValueError("SisFall split lacks a class")
        occurrences, mean, m2 = _compute_statistics(data, train, list(range(6)))
        rules = config["preprocessing"]["normalization"]
        std = np.sqrt(m2 / (occurrences - rules["std_ddof"]))
        scale = np.where(std < rules["minimum_std"], rules["small_std_scale"], std)
        write_json(attempt / "splits.json", {"folds": [{"fold": 0, "subjects": names}]})
        write_json(
            attempt / "normalization.json",
            {
                "features": FEATURES,
                "rules": rules,
                "folds": [
                    {
                        "fold": 0,
                        "training_subjects": names["train"],
                        "training_windows": len(train),
                        "sample_occurrences": occurrences,
                        "mean": mean.tolist(),
                        "scale": scale.tolist(),
                        "std": std.tolist(),
                    }
                ],
            },
        )
        write_json(attempt / "trials.json", trials)
        write_json(attempt / "source_manifest.json", manifest)
        write_json(attempt / "exclusions.json", exclusions)
        write_json(
            attempt / "source_audit.json",
            {
                "status": "passed_with_recorded_discrepancies",
                "warnings": warnings,
                "duplicate_content_across_subjects": False,
            },
        )
        files = {p.name: file_hash(p) for p in attempt.iterdir() if p.is_file()}
        identity = hashlib.sha256(
            (files["windows.npy"] + files["window_index.npz"]).encode()
        ).hexdigest()
        summary = {
            "status": "passed",
            "dataset": "sisfall",
            "effective_config": config,
            "features": FEATURES,
            "data_content_id": identity,
            "split_id": files["splits.json"],
            "normalization_id": files["normalization.json"],
            "files": files,
            "preparation_code_sha256": file_hash(__file__),
            "trial_count": len(trials),
            "subject_count": len(set(index["subject"])),
            "window_count": count,
            "raw_trial_count": len(raw) + len(exclusions),
            "excluded_trial_count": len(exclusions),
            "fall_trials": sum(t["label"] for t in trials),
            "fall_windows": int(index["label"].sum()),
            "reference_windows": 635657,
            "reference_fall_windows": 12844,
            "window_count_delta": count - 635657,
            "fall_window_count_delta": int(index["label"].sum()) - 12844,
            "warnings": len(warnings),
        }
        write_json(attempt / "summary.json", summary)
        del data
        SisFallDataset(attempt, config)
        verify_sources(attempt)
        attempt.rename(out)
        return summary
    except BaseException as error:
        write_json(attempt / "failure.json", {"status": "failed", "error": repr(error)})
        raise
