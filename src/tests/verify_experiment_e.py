"""Independently recalculate E thresholds and scores from saved predictions."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_e import (
    CONDITIONS,
    METRICS,
    STUDENTS,
    TEACHERS,
    checked_source,
    completed,
    mapped_teacher_stats,
    plan,
    read,
)
from models.base import PredictionCache
from preprocessing.kfall import file_hash, load
from preprocessing.sisfall import SisFallDataset
from preprocessing.sisfall_e import SisFallNineDataset
from tests.verify_experiment_0 import independent_score


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _same(a, b):
    return np.isclose(float(a), float(b), rtol=0, atol=1e-12)


def verify(directory):
    out = Path(directory).resolve()
    report, identity, config = (
        read(out / name) for name in ("run.json", "identity.json", "config.json")
    )
    if report["status"] != "passed" or report["experiment"] != "E":
        raise ValueError("E execution incomplete")
    smoke, folds = report["smoke_only"], identity["folds"]
    if (
        smoke
        and report["test_data_used"]
        or not smoke
        and (not report["test_data_used"] or set(folds) != set(range(5)))
    ):
        raise ValueError("E test usage or fold scope differs")
    for name, sha in identity["source_code_hashes"].items():
        if file_hash(out / "reproducibility/src" / name) != sha:
            raise ValueError("E preserved source differs: " + name)
    for folder, files in identity["prepared"].items():
        for name, sha in files.items():
            if file_hash(Path(folder) / name) != sha:
                raise ValueError("E prepared file differs: " + name)
    kfall_path = (R2 / "configs" / config["student_prepared_dir"]).resolve()
    nine_kfall_path = (R2 / "configs" / config["prepared_dir"]).resolve()
    sisfall_path = (R2.parent / config["sisfall"]["prepared_dir"]).resolve()
    nine_path = (R2.parent / config["sisfall_nine_prepared_dir"]).resolve()
    kfall = load(kfall_path)
    kfall9 = load(nine_kfall_path, config)
    sisfall = SisFallDataset(sisfall_path, config)
    nine = SisFallNineDataset(nine_path, sisfall_path)
    jobs = plan(folds, bool(identity["reuse_approval"]) and not smoke)
    if read(out / "execution_plan.json") != jobs:
        raise ValueError("E execution plan differs")
    records = {job["job_id"]: completed(out, job, smoke) for job in jobs}
    if any(value is None for value in records.values()):
        raise ValueError("E completed job missing")
    six = config["datasets"]["kfall"]["feature_sets"]["six_axis"]
    nine_features = config["datasets"]["kfall"]["feature_sets"]["nine_channel"]
    six_stats = sisfall.fit_normalization(0, sisfall.features)
    nine_stats = nine.fit_normalization(0, nine.features)
    teacher_stats = {
        "cnn4_6ch": six_stats,
        "cnn4_9ch": mapped_teacher_stats(nine_stats, nine_features),
    }
    teacher_ids = {}
    for t in TEACHERS:
        marker = records[f"sisfall/teacher/{t}"]
        expected = six_stats if t == "cnn4_6ch" else nine_stats
        if marker["normalization"] != expected or marker["save_restore_verified"] is not True:
            raise ValueError("E teacher normalization/restore differs")
        teacher_ids[t] = file_hash(out / marker["directory"] / "model.keras")
        if marker.get("reuse_source"):
            source, _, _ = checked_source(
                marker["reuse_source"]["run"], marker["reuse_source"]["marker"]
            )
            if file_hash(source / "model.keras") != teacher_ids[t]:
                raise ValueError("E reused teacher weights differ")
    values_checked = 0
    rows = []
    for fold in folds:
        stats = kfall.fit_normalization(fold, six)
        count = {"train": identity["train_windows"], "validation": identity["validation_windows"]}
        views = {
            part: kfall.view(
                fold, part, six, stats, count=count[part] if smoke else None, balanced_only=True
            )
            for part in ("train", "validation")
        }
        if not smoke:
            views["test"] = kfall.view(fold, "test", six, stats)
        for t in TEACHERS:
            features = six if t == "cnn4_6ch" else nine_features
            for part in ("train", "validation"):
                source_dataset = kfall if t == "cnn4_6ch" else kfall9
                view = source_dataset.view(
                    fold,
                    part,
                    features,
                    teacher_stats[t],
                    count=count[part] if smoke else None,
                    balanced_only=True,
                )
                cache = PredictionCache.load(out / "caches" / f"fold{fold}_{t}_{part}.npz")
                if (
                    cache.model_id != teacher_ids[t]
                    or cache.normalization_source != teacher_stats[t]
                    or cache.dataset_id != kfall.summary["data_content_id"]
                    or cache.split_id != kfall.summary["split_id"]
                    or cache.fold != fold
                    or cache.part != part
                    or not np.array_equal(cache.window_ids, view.ids)
                    or not np.array_equal(cache.window_ids, views[part].ids)
                    or not np.array_equal(cache.labels, view.labels)
                ):
                    raise ValueError("E teacher cache/window alignment differs")
        for student in STUDENTS:
            initial = records[f"fold{fold}/initial/{student}"]
            initial_id = file_hash(out / initial["directory"] / "initial.weights.h5")
            if initial.get("reuse_source"):
                source, _, _ = checked_source(
                    initial["reuse_source"]["run"], initial["reuse_source"]["marker"]
                )
                if file_hash(source / "initial.weights.h5") != initial_id:
                    raise ValueError("E initial reuse differs")
            for condition in CONDITIONS:
                marker = records[f"fold{fold}/student/{student}/{condition}"]
                folder, row = out / marker["directory"], marker["result"]
                if (
                    row != read(folder / "metrics.json")
                    or row["fold"] != fold
                    or row["setting"] != f"{student}|{condition}"
                    or row["normalization_id"] != stats["normalization_id"]
                    or row["initial_weights_id"] != initial_id
                    or row["teacher_id"] != teacher_ids.get(condition)
                    or marker["initial_weights_id"] != initial_id
                    or not all(
                        marker.get(k) is True
                        for k in (
                            "shared_initialization_verified",
                            "teacher_frozen_verified",
                            "save_restore_verified",
                        )
                    )
                ):
                    raise ValueError("E student provenance differs")
                if file_hash(folder / "model.keras") != row["weights_id"]:
                    raise ValueError("E student model hash differs")
                predictions = {}
                for part, filename in (
                    ("validation", "validation_predictions.npz"),
                    (
                        "validation" if smoke else "test",
                        "validation_check_predictions.npz" if smoke else "test_predictions.npz",
                    ),
                ):
                    cache = PredictionCache.load(folder / filename)
                    view = views[part]
                    if (
                        cache.model_id != row["weights_id"]
                        or cache.normalization_source != stats
                        or cache.fold != fold
                        or cache.part != part
                        or not np.array_equal(cache.window_ids, view.ids)
                        or not np.array_equal(cache.labels, view.labels)
                        or not np.array_equal(cache.trial_ids, view.trial_ids)
                        or not np.array_equal(cache.trial_truth, view.trial_truth)
                    ):
                        raise ValueError("E student prediction identity differs")
                    predictions[filename] = cache
                validation = predictions["validation_predictions.npz"]
                decision = max(
                    (
                        independent_score(validation, threshold)
                        for threshold in config["evaluation"]["threshold_candidates"]
                    ),
                    key=lambda value: (value["trial_gmean"], -value["threshold"]),
                )["threshold"]
                if (
                    read(folder / "thresholds.json")["selected"] != decision
                    or row["selected_threshold"] != decision
                ):
                    raise ValueError("E validation-selected threshold differs")
                target = predictions[
                    "validation_check_predictions.npz" if smoke else "test_predictions.npz"
                ]
                for criterion, threshold in (
                    ("fixed", config["evaluation"]["fixed_threshold"]),
                    ("selected", decision),
                ):
                    scores = independent_score(target, threshold)
                    for metric, value in scores.items():
                        if not _same(row[criterion + "_" + metric], value):
                            raise ValueError("E independent metric differs")
                        values_checked += 1
                if marker.get("reuse_source"):
                    source, _, _ = checked_source(
                        marker["reuse_source"]["run"], marker["reuse_source"]["marker"]
                    )
                    if (
                        file_hash(source / "model.keras") != row["weights_id"]
                        or row["training_seconds"] != 0
                    ):
                        raise ValueError("E reused student source differs")
                rows.append(row)
    if (
        len(rows) != 9 * len(folds)
        or report["result_rows"] != len(rows)
        or len(records) != 2 + 12 * len(folds)
    ):
        raise ValueError("E result/work count differs")
    for criterion in ("fixed", "selected"):
        table = _csv(out / f"results_{criterion}.csv")
        if len(table) != len(rows):
            raise ValueError("E result CSV count differs")
        for actual, saved in zip(rows, table):
            if saved["setting"] != actual["setting"] or int(saved["fold"]) != actual["fold"]:
                raise ValueError("E result CSV identity differs")
            for metric in METRICS:
                if not _same(saved[metric], actual[criterion + "_" + metric]):
                    raise ValueError("E result CSV value differs")
    if not smoke:
        lookup = {(r["fold"], r["setting"]): r for r in rows}
        for saved in _csv(out / "summary.csv"):
            values = [
                lookup[f, saved["setting"]][saved["criterion"] + "_" + saved["metric"]]
                for f in range(5)
            ]
            if not _same(saved["mean"], np.mean(values)) or not _same(
                saved["sd"], np.std(values, ddof=1)
            ):
                raise ValueError("E summary differs")
        for saved in _csv(out / "paired_differences.csv"):
            right, left = saved["comparison"].split("-")
            key = saved["criterion"] + "_" + saved["metric"]
            delta = (
                lookup[int(saved["fold"]), f"{saved['student']}|{right}"][key]
                - lookup[int(saved["fold"]), f"{saved['student']}|{left}"][key]
            )
            if not _same(saved["delta"], delta):
                raise ValueError("E paired difference differs")
        paired = _csv(out / "paired_differences.csv")
        comparisons = _csv(out / "comparison_summary.csv")
        if len(comparisons) != 90 or len(paired) != 450:
            raise ValueError("E paired/summary comparison count differs")
        for saved in comparisons:
            values = [
                float(row["delta"])
                for row in paired
                if all(
                    row[key] == saved[key]
                    for key in ("student", "comparison", "criterion", "metric")
                )
            ]
            if (
                len(values) != 5
                or not _same(saved["mean_delta"], np.mean(values))
                or not _same(saved["sd_delta"], np.std(values, ddof=1))
                or int(saved["improved_folds"]) != sum(value > 0 for value in values)
                or int(saved["tied_folds"]) != sum(value == 0 for value in values)
                or int(saved["worse_folds"]) != sum(value < 0 for value in values)
            ):
                raise ValueError("E comparison summary differs")
    return {
        "status": "passed",
        "smoke_only": smoke,
        "test_data_used": report["test_data_used"],
        "student_results": len(rows),
        "completed_jobs": len(records),
        "metric_values_verified": values_checked,
        "full_summary_verified": not smoke,
        "current_sources_match_run": all(
            (R2 / name).is_file() and file_hash(R2 / name) == sha
            for name, sha in identity["source_code_hashes"].items()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = verify(args.directory)
    (args.directory / "verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))
