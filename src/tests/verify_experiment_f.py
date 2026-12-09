"""Recalculate F teacher/student predictions, thresholds and paired summaries."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_f import CONDITIONS, METRICS, STUDENT, TEACHERS, completed, plan
from models.base import PredictionCache
from preprocessing.kfall import file_hash, load
from tests.verify_experiment_0 import independent_score


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def same(a, b):
    return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-9))


def compare(cache, view, model_id):
    if (
        cache.model_id != model_id
        or cache.dataset_id != view.dataset_id
        or cache.split_id != view.split_id
        or cache.normalization_source != view.normalization_source
        or cache.fold != view.fold
        or cache.part != view.part
        or cache.class_order != view.class_order
        or list(cache.features) != list(view.features)
    ):
        raise ValueError("F prediction provenance differs")
    for a, b in (
        (cache.window_ids, view.ids),
        (cache.labels, view.labels),
        (cache.trial_ids, view.trial_ids),
        (cache.trial_truth, view.trial_truth),
    ):
        np.testing.assert_array_equal(a, b)


def verify(directory):
    out = Path(directory).resolve()
    report, identity, config = (
        read(out / name) for name in ("run.json", "identity.json", "config.json")
    )
    if report["status"] != "passed" or report["experiment"] != "F":
        raise ValueError("F run incomplete")
    smoke = report["smoke_only"]
    if report["test_data_used"] == smoke or not smoke and set(identity["folds"]) != set(range(5)):
        raise ValueError("F test use or fold scope differs")
    for name, sha in identity["source_code_hashes"].items():
        if file_hash(out / "reproducibility/src" / name) != sha:
            raise ValueError("F preserved source differs: " + name)
    for folder, files in identity["prepared"].items():
        for name, sha in files.items():
            if file_hash(Path(folder) / name) != sha:
                raise ValueError("F prepared file differs: " + name)
    if identity["regression_gate"]["status"] != "passed":
        raise ValueError("F regression gate missing")
    six_path = (R2 / "configs" / config["student_prepared_dir"]).resolve()
    nine_path = (R2 / "configs" / config["prepared_dir"]).resolve()
    data = {"six_axis": load(six_path), "nine_channel": load(nine_path, config)}
    jobs = plan(identity["folds"], bool(identity["reuse_approval"]) and not smoke)
    if read(out / "execution_plan.json") != jobs:
        raise ValueError("F execution plan differs")
    records = {job["job_id"]: completed(out, job, smoke) for job in jobs}
    if any(record is None for record in records.values()) or len(
        list((out / "completed").glob("*.json"))
    ) != len(jobs):
        raise ValueError("F completed job missing")
    features = config["datasets"]["kfall"]["feature_sets"]
    counts = {"train": identity["train_windows"], "validation": identity["validation_windows"]}
    views = {}

    def view(fold, part, profile):
        key = (fold, part, profile)
        if key not in views:
            dataset = data[profile]
            stats = dataset.fit_normalization(fold, features[profile])
            views[key] = dataset.view(
                fold,
                part,
                features[profile],
                stats,
                count=counts[part] if smoke and part in counts else None,
                balanced_only=True,
            )
        return views[key]

    teacher_rows, student_rows = [], []
    metric_values = 0
    for fold in identity["folds"]:
        teacher_ids = {}
        for name in TEACHERS:
            profile = "six_axis" if name.endswith("6ch") else "nine_channel"
            marker = records[f"fold{fold}/teacher/{name}"]
            folder = out / marker["directory"]
            row = marker["result"]
            model_id = file_hash(folder / "model.keras")
            teacher_ids[name] = model_id
            for part, filename in (
                ("train", "train_probability.npz"),
                ("validation", "validation_predictions.npz"),
                (
                    "validation" if smoke else "test",
                    "validation_check_predictions.npz" if smoke else "test_predictions.npz",
                ),
            ):
                compare(
                    PredictionCache.load(folder / filename), view(fold, part, profile), model_id
                )
            teacher_rows.append((row, folder, profile))
        initial = records[f"fold{fold}/initial/{STUDENT}"]
        initial_id = file_hash(out / initial["directory"] / "initial.weights.h5")
        if initial["job"]["action"] == "reuse":
            ref = initial["reuse_source"]
            source = Path(ref["run"])
            if (
                file_hash(source / "completed" / ref["marker"]) != ref["marker_sha256"]
                or file_hash(
                    source
                    / read(source / "completed" / ref["marker"])["directory"]
                    / "initial.weights.h5"
                )
                != initial_id
            ):
                raise ValueError("F initial reuse source differs")
        for condition in CONDITIONS:
            marker = records[f"fold{fold}/student/{STUDENT}/{condition}"]
            folder, row = out / marker["directory"], marker["result"]
            if (
                row["initial_weights_id"] != initial_id
                or row["teacher_id"] != teacher_ids.get(condition)
                or row["normalization_id"]
                != view(fold, "train", "six_axis").normalization_source["normalization_id"]
            ):
                raise ValueError("F student provenance differs")
            model_id = file_hash(folder / "model.keras")
            for part, filename in (
                ("validation", "validation_predictions.npz"),
                (
                    "validation" if smoke else "test",
                    "validation_check_predictions.npz" if smoke else "test_predictions.npz",
                ),
            ):
                compare(
                    PredictionCache.load(folder / filename), view(fold, part, "six_axis"), model_id
                )
            if marker.get("reuse_source"):
                ref = marker["reuse_source"]
                source = Path(ref["run"])
                if (
                    file_hash(source / "completed" / ref["marker"]) != ref["marker_sha256"]
                    or file_hash(
                        source
                        / read(source / "completed" / ref["marker"])["directory"]
                        / "model.keras"
                    )
                    != model_id
                ):
                    raise ValueError("F student reuse source differs")
            student_rows.append((row, folder, "six_axis"))
    for row, folder, _profile in teacher_rows + student_rows:
        if row != read(folder / "metrics.json") or row["weights_id"] != file_hash(
            folder / "model.keras"
        ):
            raise ValueError("F row/model differs")
        val = PredictionCache.load(folder / "validation_predictions.npz")
        selected = max(
            (
                independent_score(val, threshold)
                for threshold in config["evaluation"]["threshold_candidates"]
            ),
            key=lambda value: (value["trial_gmean"], -value["threshold"]),
        )["threshold"]
        if (
            selected != read(folder / "thresholds.json")["selected"]
            or selected != row["selected_threshold"]
        ):
            raise ValueError("F selected threshold differs")
        target = PredictionCache.load(
            folder / ("validation_check_predictions.npz" if smoke else "test_predictions.npz")
        )
        for criterion, threshold in (
            ("fixed", config["evaluation"]["fixed_threshold"]),
            ("selected", selected),
        ):
            scores = independent_score(target, threshold)
            for metric, value in scores.items():
                if not same(row[f"{criterion}_{metric}"], value):
                    raise ValueError("F independent metric differs")
                metric_values += 1
    if (
        len(teacher_rows) != 4 * len(identity["folds"])
        or len(student_rows) != 5 * len(identity["folds"])
        or report["teacher_results"] != len(teacher_rows)
        or report["student_results"] != len(student_rows)
    ):
        raise ValueError("F result count differs")
    for label, rows in (("teacher", teacher_rows), ("student", student_rows)):
        lookup = {(r["fold"], r["setting"]): r for r, _, _ in rows}
        if len(lookup) != len(rows):
            raise ValueError("F duplicate fold/setting")
        for criterion in ("fixed", "selected"):
            saved = table(out / f"{label}_results_{criterion}.csv")
            if len(saved) != len(rows):
                raise ValueError("F result table count differs")
            for item in saved:
                row = lookup[int(item["fold"]), item["setting"]]
                for metric in METRICS:
                    if not same(item[metric], row[f"{criterion}_{metric}"]):
                        raise ValueError("F result table value differs")
        if not smoke:
            for item in table(out / f"{label}_summary.csv"):
                values = [
                    lookup[fold, item["setting"]][item["criterion"] + "_" + item["metric"]]
                    for fold in range(5)
                ]
                if not same(item["mean"], np.mean(values)) or not same(
                    item["sd"], np.std(values, ddof=1)
                ):
                    raise ValueError("F summary differs")
            paired = table(out / f"{label}_paired_differences.csv")
            for item in paired:
                right, left = item["comparison"].split("-")
                key = item["criterion"] + "_" + item["metric"]
                delta = lookup[int(item["fold"]), right][key] - lookup[int(item["fold"]), left][key]
                if not same(item["delta"], delta):
                    raise ValueError("F paired difference differs")
            for item in table(out / f"{label}_comparison_summary.csv"):
                values = [
                    float(p["delta"])
                    for p in paired
                    if all(p[key] == item[key] for key in ("comparison", "criterion", "metric"))
                ]
                if (
                    len(values) != 5
                    or not same(item["mean_delta"], np.mean(values))
                    or not same(item["sd_delta"], np.std(values, ddof=1))
                    or int(item["improved_folds"]) != sum(v > 0 for v in values)
                ):
                    raise ValueError("F paired summary differs")
    return {
        "status": "passed",
        "smoke_only": smoke,
        "test_data_used": report["test_data_used"],
        "teacher_results": len(teacher_rows),
        "student_results": len(student_rows),
        "completed_jobs": len(records),
        "metric_values_verified": metric_values,
        "full_summary_verified": not smoke,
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
