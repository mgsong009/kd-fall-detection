"""Independently recompute B metrics, identities, summaries, and completion hashes."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_b import METRICS, completed, make_plan
from models.base import PredictionCache
from preprocessing.kfall import file_hash, load
from tests.verify_experiment_0 import independent_score


def verify(directory):
    out = Path(directory).resolve()
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    report = read(out / "run.json")
    identity = read(out / "identity.json")
    config = read(out / "config.json")
    if report["status"] != "passed" or report["experiment"] != "B":
        raise ValueError("B run not complete")
    smoke = report["smoke_only"]
    if report["test_data_used"] != (not smoke):
        raise ValueError("Test use declaration differs")
    for name, sha in identity["source_code_hashes"].items():
        if file_hash(R2 / name) != sha:
            raise ValueError("Current execution sources changed: " + name)
    prepared = Path(identity["prepared_directory"])
    for name, sha in identity["prepared_files"].items():
        if file_hash(prepared / name) != sha:
            raise ValueError("Prepared file changed: " + name)
    dataset = load(prepared, config)
    plan = read(out / "execution_plan.json")
    approvals = {j["job_id"]: j["source_reference"] for j in plan if j["action"] == "reuse"}
    if plan != make_plan(config, identity["folds"], approvals):
        raise ValueError("Plan differs")
    if not smoke and set(identity["folds"]) != set(range(5)):
        raise ValueError("Full folds incomplete")
    records = {j["job_id"]: completed(out, j, smoke) for j in plan}
    if any(v is None for v in records.values()) or len(
        list((out / "completed").glob("*.json"))
    ) != len(plan):
        raise ValueError("Completion set missing/duplicated")
    feature_sets = config["datasets"]["kfall"]["feature_sets"]
    views = {}

    def view(fold, part, profile="six_axis"):
        channels = feature_sets[profile]
        key = (fold, part, profile)
        if key not in views:
            count = (
                identity[part + "_windows"] if smoke and part in ["train", "validation"] else None
            )
            views[key] = dataset.view(
                fold,
                part,
                channels,
                dataset.fit_normalization(fold, channels),
                count=count,
                balanced_only=True,
            )
        return views[key]

    def annotations(cache, fold, part, model_hash, profile="six_axis"):
        v = view(fold, part, profile)
        if cache.metadata != {
            **cache.metadata,
            "model_id": model_hash,
            "fold": fold,
            "part": part,
            "class_order": v.class_order,
            "features": list(v.features),
            "normalization_id": v.normalization_id,
            "normalization_source": v.normalization_source,
            "dataset_id": v.dataset_id,
            "split_id": v.split_id,
            "subset": v.subset,
        }:
            raise ValueError("Cache provenance differs")
        for a, b in [
            (cache.window_ids, v.ids),
            (cache.labels, v.labels),
            (cache.trial_ids, v.trial_ids),
            (cache.trial_truth, v.trial_truth),
        ]:
            np.testing.assert_array_equal(a, b)

    cells = 0
    results = []
    for j in plan:
        r = records[j["job_id"]]
        folder = out / r["directory"]
        if j["role"] == "initial":
            continue
        h = read(folder / "history.json")
        if (
            h["seed"] != 42 + j["fold"]
            or h["epochs"] != len(h["history"])
            or h["epochs"] > config["training"]["max_epochs"]
        ):
            raise ValueError("Learning seed or epochs differ")
        if h["best_validation_loss"] != min(e["validation_loss"] for e in h["history"]):
            raise ValueError("Best checkpoint loss differs")
        model_sha = file_hash(folder / "model.keras")
        if j["role"] == "teacher":
            for part in ["train", "validation"]:
                annotations(
                    PredictionCache.load(folder / (part + "_probability.npz")),
                    j["fold"],
                    part,
                    model_sha,
                    j["features"],
                )
            if not r.get("teacher_frozen") or not r.get("restore_verified"):
                raise ValueError("Teacher invariants absent")
            continue
        initial = out / records[j["initial_job"]]["directory"] / "initial.weights.h5"
        if r["initial_weights_id"] != file_hash(initial) or h["initial_weights_id"] != file_hash(
            initial
        ):
            raise ValueError("Initial dependency differs")
        val = PredictionCache.load(folder / "validation_predictions.npz")
        annotations(val, j["fold"], "validation", model_sha)
        thresholds = read(folder / "thresholds.json")
        candidates = [
            independent_score(val, t) for t in config["evaluation"]["threshold_candidates"]
        ]
        selected = max(candidates, key=lambda x: (x["trial_gmean"], -x["threshold"]))["threshold"]
        if thresholds["source"] != "validation" or thresholds["selected"] != selected:
            raise ValueError("Threshold selection differs")
        if len(thresholds["candidates"]) != len(candidates):
            raise ValueError("Threshold candidate table length differs")
        for stored, expected in zip(thresholds["candidates"], candidates):
            for key in ["threshold", "trial_sens", "trial_spec", "trial_gmean"]:
                stored_key = {
                    "trial_sens": "sens",
                    "trial_spec": "spec",
                    "trial_gmean": "gmean",
                }.get(key, key)
                if not np.isclose(
                    stored.get(stored_key, stored.get(key)), expected[key], atol=1e-12, rtol=0
                ):
                    raise ValueError("Threshold candidate metric differs")
        part = "validation" if smoke else "test"
        prediction = PredictionCache.load(
            folder / ("validation_check_predictions.npz" if smoke else "test_predictions.npz")
        )
        annotations(prediction, j["fold"], part, model_sha, j["features"])
        row = r["result"]
        if row != read(folder / "metrics.json") or row["weights_id"] != model_sha:
            raise ValueError("Metric provenance differs")
        if row["parameters"] != config["models"][j["model"]]["audit_parameters"]:
            raise ValueError("Parameter count differs")
        for criterion, t in [
            ("fixed", config["evaluation"]["fixed_threshold"]),
            ("selected", selected),
        ]:
            for key, value in independent_score(prediction, t).items():
                if not np.isclose(value, row[criterion + "_" + key], rtol=0, atol=1e-12):
                    raise ValueError("Metric differs")
                cells += 1
        results.append(row)
    if len(results) != 3 * len(identity["folds"]):
        raise ValueError("Incomplete student set")
    with (out / "fold_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    lookup = {(r["fold"], r["setting"]): r for r in results}
    if len(raw) != len(results):
        raise ValueError("CSV row count differs")
    seen = set()
    for row in raw:
        key = (int(row["fold"]), row["setting"])
        if key in seen or key not in lookup:
            raise ValueError("CSV duplicate/unknown key")
        seen.add(key)
        for name, value in lookup[key].items():
            if isinstance(value, (int, float)):
                if not np.isclose(float(row[name]), value, atol=1e-12, rtol=0):
                    raise ValueError("Raw CSV value differs")
            elif row[name] != value:
                raise ValueError("Raw CSV source differs")
    for criterion in ["fixed", "selected"]:
        with (out / f"results_{criterion}.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            if reader.fieldnames != ["setting", "fold", *METRICS, "tu"] or len(rows) != len(
                results
            ):
                raise ValueError("Submission schema differs")
        if len({(r["fold"], r["setting"]) for r in rows}) != len(rows):
            raise ValueError("Submission duplicate")
        for row in rows:
            expected = lookup[(int(row["fold"]), row["setting"])]
            for m in METRICS + ["tu"]:
                value = expected[criterion + "_" + ("threshold" if m == "tu" else m)]
                if not np.isclose(float(row[m]), value, atol=1e-12, rtol=0):
                    raise ValueError("Submission metric differs")
    if not smoke:
        with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            summary = list(csv.DictReader(stream))
        if len(summary) != 6 or len({(r["setting"], r["criterion"]) for r in summary}) != 6:
            raise ValueError("Summary set differs")
        for row in summary:
            source = [r for r in results if r["setting"] == row["setting"]]
            for metric in METRICS:
                values = [r[row["criterion"] + "_" + metric] for r in source]
                for suffix, value in [("mean", np.mean(values)), ("sd", np.std(values, ddof=1))]:
                    if not np.isclose(float(row[metric + "_" + suffix]), value, atol=1e-12, rtol=0):
                        raise ValueError("Summary differs")
        with (out / "paired_differences.csv").open(encoding="utf-8-sig", newline="") as stream:
            differences = list(csv.DictReader(stream))
        if len(differences) != 150:
            raise ValueError("Paired difference count differs")
        groups = {}
        for row in differences:
            right, left = row["comparison"].split("-")
            fold = int(row["fold"])
            key = row["criterion"] + "_" + row["metric"]
            a = lookup[(fold, row["student"] + "|" + left)][key]
            b = lookup[(fold, row["student"] + "|" + right)][key]
            if not np.isclose(float(row["delta"]), b - a, atol=1e-12, rtol=0):
                raise ValueError("Paired delta differs")
            groups.setdefault(
                (row["student"], row["comparison"], row["criterion"], row["metric"]), []
            ).append((fold, b - a))
        if len(groups) != 30 or any(
            sorted(f for f, d in pairs) != list(range(5)) for pairs in groups.values()
        ):
            raise ValueError("Paired groups differ")
        with (out / "comparison_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            comparison = list(csv.DictReader(stream))
        if len(comparison) != 30:
            raise ValueError("Comparison summary count differs")
        for row in comparison:
            values = [
                d
                for f, d in groups[
                    (row["student"], row["comparison"], row["criterion"], row["metric"])
                ]
            ]
            expected = {
                "mean_delta": np.mean(values),
                "sd_delta": np.std(values, ddof=1),
                "improved_folds": sum(v > 0 for v in values),
                "tied_folds": sum(v == 0 for v in values),
                "worse_folds": sum(v < 0 for v in values),
            }
            for k, v in expected.items():
                if not np.isclose(float(row[k]), v, atol=1e-12, rtol=0):
                    raise ValueError("Comparison summary differs")
    with (out / "timing.csv").open(encoding="utf-8-sig", newline="") as stream:
        timing = list(csv.DictReader(stream))
    expected_training = [j for j in plan if j["role"] != "initial"]
    if len(timing) != len(expected_training):
        raise ValueError("Timing rows differ")
    timing_lookup = {(int(r["fold"]), r["role"], r["setting"]): r for r in timing}
    if len(timing_lookup) != len(timing):
        raise ValueError("Duplicate timing")
    for j in expected_training:
        row = timing_lookup[(j["fold"], j["role"], j["setting"])]
        h = read(out / records[j["job_id"]]["directory"] / "history.json")
        for name, value in [
            ("original_training_seconds", h["seconds"]),
            ("new_training_seconds", 0 if j["action"] == "reuse" else h["seconds"]),
        ]:
            if not np.isclose(float(row[name]), value, atol=1e-9, rtol=0):
                raise ValueError("Timing value differs")
    if smoke and any(p.name == "test_predictions.npz" for p in out.rglob("*.npz")):
        raise ValueError("Smoke produced test predictions")
    return {
        "status": "passed",
        "run_directory": str(out),
        "smoke_only": smoke,
        "test_data_used": not smoke,
        "student_results": len(results),
        "completed_jobs": len(records),
        "metric_cells_verified": cells,
        "legacy_dependencies": False,
        "current_sources_match_run": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    result = verify(args.directory)
    if args.report:
        if args.report.exists():
            raise FileExistsError("Report exists")
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
