"""Independently verify D jobs, A/B references, thresholds, metrics and summaries."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_d import METRICS, completed, make_plan, summarize
from models.base import PredictionCache
from preprocessing.kfall import file_hash, load
from tests.verify_experiment_0 import independent_score


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(directory):
    out = Path(directory).resolve()
    run, identity, config = (
        read(out / name) for name in ["run.json", "identity.json", "config.json"]
    )
    if run["status"] != "passed" or run["experiment"] != "D":
        raise ValueError("D run incomplete")
    smoke = run["smoke_only"]
    if run["test_data_used"] == smoke:
        raise ValueError("D test use declaration differs")
    for name, sha in identity["source_code_hashes"].items():
        if file_hash(out / "reproducibility/src" / name) != sha:
            raise ValueError("D preserved execution source changed: " + name)
    prepared = Path(identity["prepared_directory"])
    for name, sha in identity["prepared_files"].items():
        if file_hash(prepared / name) != sha:
            raise ValueError("D prepared data changed: " + name)
    dataset = load(prepared, config)
    plan = read(out / "execution_plan.json")
    approved = {j["job_id"]: j["source_reference"] for j in plan if j["action"] == "reuse"}
    if plan != make_plan(config, identity["folds"], approved):
        raise ValueError("D plan differs")
    if not smoke and (
        set(identity["folds"]) != set(range(5)) or len(plan) != 90 or len(approved) != 75
    ):
        raise ValueError("D full plan incomplete")
    records = {j["job_id"]: completed(out, j, smoke) for j in plan}
    if any(v is None for v in records.values()) or len(
        list((out / "completed").glob("*.json"))
    ) != len(plan):
        raise ValueError("D completion marker missing or duplicated")
    for job in plan:
        if job["action"] == "reuse":
            ref = job["source_reference"]
            source = Path(ref["run_directory"])
            marker = source / "completed" / ref["marker"]
            if (
                file_hash(marker) != ref["marker_sha256"]
                or records[job["job_id"]].get("reuse_source") != ref
            ):
                raise ValueError("D reused source changed: " + job["job_id"])
            old = read(marker)
            if old["job"]["job_id"] != ref["source_job_id"]:
                raise ValueError("D reused source job identity differs")
    views = {}

    def view(fold, part, profile):
        key = (fold, part, profile)
        if key not in views:
            channels = config["datasets"]["kfall"]["feature_sets"][profile]
            stats = dataset.fit_normalization(fold, channels)
            count = (
                identity[part + "_windows"] if smoke and part in ["train", "validation"] else None
            )
            views[key] = dataset.view(fold, part, channels, stats, count=count, balanced_only=True)
        return views[key]

    def compare(cache, target, fold, part):
        if cache.fold != fold or cache.part != part or cache.class_order != target.class_order:
            raise ValueError("D cache fold/part/classes differ")
        for actual, expected in [
            (cache.window_ids, target.ids),
            (cache.labels, target.labels),
            (cache.trial_ids, target.trial_ids),
            (cache.trial_truth, target.trial_truth),
        ]:
            np.testing.assert_array_equal(actual, expected)
        if cache.dataset_id != target.dataset_id or cache.split_id != target.split_id:
            raise ValueError("D cache data/split source differs")

    metric_count = 0
    rows = []
    for fold in identity["folds"]:
        for name, profile in [("cnn4_6ch", "six_axis"), ("cnn4_9ch", "nine_channel")]:
            record = records[f"fold{fold}/teacher/{name}"]
            folder = out / record["directory"]
            model_id = file_hash(folder / "model.keras")
            for part in ["train", "validation"]:
                cache = PredictionCache.load(folder / (part + "_probability.npz"))
                compare(cache, view(fold, part, profile), fold, part)
                if cache.model_id != model_id or list(cache.features) != list(
                    view(fold, part, profile).features
                ):
                    raise ValueError("D teacher cache model/features differ")
        for student in config["experiments"]["definitions"]["D"]["students"]:
            initial = records[f"fold{fold}/initial/{student}"]
            initial_id = file_hash(out / initial["directory"] / "initial.weights.h5")
            for mode in ["alone", "cnn4_6ch", "cnn4_9ch"]:
                key = f"fold{fold}/student/{student}/{mode}"
                record = records[key]
                folder = out / record["directory"]
                row = record["result"]
                if record["initial_weights_id"] != initial_id:
                    raise ValueError("D student initial dependency differs")
                if row["fold"] != fold or row["setting"] != student + "|" + mode:
                    raise ValueError("D student result key differs")
                model_id = file_hash(folder / "model.keras")
                if row["weights_id"] != model_id:
                    raise ValueError("D model identity differs")
                val = PredictionCache.load(folder / "validation_predictions.npz")
                compare(val, view(fold, "validation", "six_axis"), fold, "validation")
                threshold = read(folder / "thresholds.json")
                table = [
                    independent_score(val, t) for t in config["evaluation"]["threshold_candidates"]
                ]
                selected = max(table, key=lambda x: (x["trial_gmean"], -x["threshold"]))[
                    "threshold"
                ]
                if threshold["source"] != "validation" or threshold["selected"] != selected:
                    raise ValueError("D selected threshold differs")
                test_part = "validation" if smoke else "test"
                filename = "validation_check_predictions.npz" if smoke else "test_predictions.npz"
                test = PredictionCache.load(folder / filename)
                compare(test, view(fold, test_part, "six_axis"), fold, test_part)
                if test.model_id != model_id or val.model_id != model_id:
                    raise ValueError("D prediction model source differs")
                for criterion, t in [
                    ("fixed", config["evaluation"]["fixed_threshold"]),
                    ("selected", selected),
                ]:
                    actual = independent_score(test, t)
                    if row[criterion + "_threshold"] != t:
                        raise ValueError("D row threshold differs")
                    for metric in METRICS:
                        if not np.isclose(
                            actual[metric], row[criterion + "_" + metric], rtol=0, atol=1e-12
                        ):
                            raise ValueError(f"D {key} {criterion} {metric} differs")
                        metric_count += 1
                rows.append(row)
    if len(rows) != (12 if smoke else 60) or len({(r["fold"], r["setting"]) for r in rows}) != len(
        rows
    ):
        raise ValueError("D student result set incomplete")
    for criterion in ["fixed", "selected"]:
        csv_actual = csv_rows(out / f"results_{criterion}.csv")
        if len(csv_actual) != len(rows):
            raise ValueError("D results CSV row count differs")
        lookup = {(int(r["fold"]), r["setting"]): r for r in csv_actual}
        if len(lookup) != len(rows):
            raise ValueError("D results CSV duplicate")
        for row in rows:
            item = lookup[(row["fold"], row["setting"])]
            if not np.isclose(float(item["tu"]), row[criterion + "_threshold"], rtol=0, atol=1e-12):
                raise ValueError("D exported threshold differs")
            for metric in METRICS:
                if not np.isclose(
                    float(item[metric]), row[criterion + "_" + metric], rtol=0, atol=1e-12
                ):
                    raise ValueError("D exported metric differs")
    if not smoke:
        if sum(j["action"] == "train" for j in plan) != 15:
            raise ValueError("D new training count differs")
        summary, differences, comparisons = summarize(rows, list(range(5)))
        for name, expected in [
            ("summary.csv", summary),
            ("paired_differences.csv", differences),
            ("comparison_summary.csv", comparisons),
        ]:
            actual = csv_rows(out / name)
            if len(actual) != len(expected):
                raise ValueError("D " + name + " row count differs")
            for left, right in zip(actual, expected):
                for key, value in right.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        if not np.isclose(float(left[key]), value, rtol=0, atol=1e-12):
                            raise ValueError("D " + name + " differs at " + key)
                    elif str(left[key]) != str(value):
                        raise ValueError("D " + name + " differs at " + key)
    return {
        "status": "passed",
        "smoke_only": smoke,
        "test_data_used": not smoke,
        "student_results": len(rows),
        "completed_jobs": len(plan),
        "reused_jobs": len(approved),
        "metric_values_verified": metric_count,
        "full_summary_verified": not smoke,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory)))
