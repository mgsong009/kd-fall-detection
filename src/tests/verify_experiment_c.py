"""Recompute C decisions/metrics and validate data, cache and reuse provenance."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_c import checked_reference, completed, make_plan, read, selections
from models.base import PredictionCache
from preprocessing.kfall import file_hash, load
from preprocessing.sisfall import FEATURES, load_prepared
from tests.verify_experiment_0 import independent_score


def verify(directory):
    out = Path(directory).resolve()
    report, identity, config = (
        read(out / name) for name in ["run.json", "identity.json", "config.json"]
    )
    if report["status"] != "passed":
        raise ValueError("C execution incomplete")
    smoke = report["smoke_only"]
    folds = identity["folds"]
    if not smoke and set(folds) != set(range(5)):
        raise ValueError("Full C requires all five folds")
    for name, sha in identity["source_code_hashes"].items():
        if file_hash(out / "reproducibility/src" / name) != sha:
            raise ValueError("C preserved source changed: " + name)
    for kind in ["kfall", "sisfall"]:
        if (
            file_hash(Path(identity[kind + "_directory"]) / "summary.json")
            != identity[kind + "_summary_sha256"]
        ):
            raise ValueError("C prepared summary changed: " + kind)
    kfall = load(identity["kfall_directory"])
    sisfall = load_prepared(
        identity["sisfall_directory"],
        config,
        reader_source=out / "reproducibility/src/preprocessing/sisfall.py",
    )
    sis_stats = sisfall.fit_normalization(0, FEATURES)
    plan = make_plan(folds)
    if read(out / "execution_plan.json") != plan:
        raise ValueError("C plan differs")
    teacher_record = completed(out, plan[0])
    teacher_id = file_hash(out / teacher_record["directory"] / "model.keras")
    if teacher_record["normalization"] != sis_stats:
        raise ValueError("C teacher normalization differs")
    records = {j["job_id"]: completed(out, j) for j in plan}
    if any(v is None for v in records.values()):
        raise ValueError("C completed job missing")
    count = {"train": identity["train_windows"], "validation": identity["validation_windows"]}
    results, verified_values = [], 0
    for fold in folds:
        chosen = selections(kfall, fold, config["reproducibility"]["base_seed"])
        if read(out / f"fold_{fold}_subjects.json") != chosen:
            raise ValueError("C selected training subjects differ")
        initial = records[f"fold{fold}/initial"]
        initial_id = file_hash(out / initial["directory"] / "initial.weights.h5")
        if initial.get("reuse_source"):
            source, _ = checked_reference(initial["reuse_source"])
            if file_hash(source / "initial.weights.h5") != initial_id:
                raise ValueError("C initial state reuse differs")
        for n, subjects in chosen.items():
            stats = kfall.fit_normalization(fold, FEATURES, subjects=subjects)
            views = {
                part: kfall.view(
                    fold,
                    part,
                    FEATURES,
                    stats,
                    subjects=subjects if part == "train" else None,
                    count=count[part] if smoke else None,
                    balanced_only=True,
                )
                for part in ["train", "validation"]
            }
            if not smoke:
                views["test"] = kfall.view(fold, "test", FEATURES, stats)
            for part, path in [
                ("train", out / "caches" / f"fold{fold}_n{n}_train.npz"),
                ("validation", out / "caches" / f"fold{fold}_validation.npz"),
            ]:
                cache = PredictionCache.load(path)
                if (
                    cache.model_id != teacher_id
                    or cache.normalization_source != sis_stats
                    or cache.normalization_id != sis_stats["normalization_id"]
                    or cache.dataset_id != kfall.summary["data_content_id"]
                    or cache.fold != fold
                    or cache.part != part
                    or not np.array_equal(cache.window_ids, views[part].ids)
                    or not np.array_equal(cache.labels, views[part].labels)
                ):
                    raise ValueError("C teacher cache provenance differs")
            for mode in ["alone", "distilled"]:
                record = records[f"fold{fold}/n{n}/{mode}"]
                folder = out / record["directory"]
                row = record["result"]
                if (
                    row != read(folder / "metrics.json")
                    or row["training_subjects"] != subjects
                    or row["subject_condition"] != n
                ):
                    raise ValueError("C result selection differs")
                if (
                    record["initial_weights_id"] != initial_id
                    or record["normalization"] != stats
                    or row["normalization_id"] != stats["normalization_id"]
                    or record["teacher_id"] != teacher_id
                    or not all(
                        record.get(k) is True
                        for k in [
                            "shared_initialization_verified",
                            "teacher_frozen_verified",
                            "save_restore_verified",
                        ]
                    )
                ):
                    raise ValueError("C student invariants differ")
                predictions = {}
                for part, filename in [
                    ("validation", "validation_predictions.npz"),
                    (
                        "validation" if smoke else "test",
                        "validation_check_predictions.npz" if smoke else "test_predictions.npz",
                    ),
                ]:
                    cache = PredictionCache.load(folder / filename)
                    view = views[part]
                    if (
                        cache.part != part
                        or cache.fold != fold
                        or cache.model_id != row["weights_id"]
                        or cache.normalization_source != stats
                        or cache.normalization_id != stats["normalization_id"]
                        or not np.array_equal(cache.window_ids, view.ids)
                        or not np.array_equal(cache.labels, view.labels)
                        or not np.array_equal(cache.trial_ids, view.trial_ids)
                        or not np.array_equal(cache.trial_truth, view.trial_truth)
                    ):
                        raise ValueError("C prediction annotations differ")
                    predictions[filename] = cache
                vc = predictions["validation_predictions.npz"]
                candidates = [
                    independent_score(vc, t) for t in config["evaluation"]["threshold_candidates"]
                ]
                decision = max(candidates, key=lambda r: (r["trial_gmean"], -r["threshold"]))[
                    "threshold"
                ]
                if (
                    read(folder / "thresholds.json")["selected"] != decision
                    or row["selected_threshold"] != decision
                ):
                    raise ValueError("C selected validation threshold differs")
                cache = predictions[
                    "validation_check_predictions.npz" if smoke else "test_predictions.npz"
                ]
                for criterion, threshold in [("fixed", 0.5), ("selected", decision)]:
                    score = independent_score(cache, threshold)
                    for metric, value in score.items():
                        if not np.isclose(row[criterion + "_" + metric], value, atol=1e-12, rtol=0):
                            raise ValueError("C independent metric differs")
                        verified_values += 1
                if record.get("reuse_source"):
                    if smoke or n != "all" or mode != "alone":
                        raise ValueError("C unapproved reused student")
                    source, old = checked_reference(record["reuse_source"])
                    if (
                        file_hash(source / "model.keras") != row["weights_id"]
                        or row["training_seconds"] != 0
                    ):
                        raise ValueError("C baseline reuse model/cost differs")
                    for part in ["validation", "test"]:
                        previous = PredictionCache.load(source / f"{part}_predictions.npz")
                        current = predictions[f"{part}_predictions.npz"]
                        if not np.array_equal(
                            previous.window_ids, current.window_ids
                        ) or not np.allclose(
                            previous.probabilities, current.probabilities, atol=1e-6, rtol=0
                        ):
                            raise ValueError(
                                "C reused baseline prediction differs from historical source"
                            )
                results.append(row)
    if len(results) != 10 * len(folds) or report["result_rows"] != len(results):
        raise ValueError("C result count differs")
    for criterion in ["fixed", "selected"]:
        with (out / f"results_{criterion}.csv").open(encoding="utf-8-sig", newline="") as stream:
            table = list(csv.DictReader(stream))
        if len(table) != len(results):
            raise ValueError("C CSV row count differs")
        for saved, actual in zip(table, results):
            if saved["setting"] != actual["setting"] or int(saved["fold"]) != actual["fold"]:
                raise ValueError("C CSV identity differs")
            for metric in ["trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec"]:
                if not np.isclose(
                    float(saved[metric]), actual[criterion + "_" + metric], atol=1e-12, rtol=0
                ):
                    raise ValueError("C CSV metric differs")
    if not smoke:
        with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            for saved in csv.DictReader(stream):
                rows = [r for r in results if r["setting"] == saved["setting"]]
                for metric in ["trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec"]:
                    values = [r[saved["criterion"] + "_" + metric] for r in rows]
                    for suffix, value in [
                        ("mean", np.mean(values)),
                        ("sd", np.std(values, ddof=1)),
                    ]:
                        if not np.isclose(
                            float(saved[metric + "_" + suffix]), value, atol=1e-12, rtol=0
                        ):
                            raise ValueError("C summary mean/SD differs")
        with (out / "paired_differences.csv").open(encoding="utf-8-sig", newline="") as stream:
            for saved in csv.DictReader(stream):
                pair = {
                    r["setting"].split("|")[-1]: r
                    for r in results
                    if r["fold"] == int(saved["fold"])
                    and r["subject_condition"] == saved["subject_condition"]
                }
                key = saved["criterion"] + "_" + saved["metric"]
                delta = pair["distilled"][key] - pair["alone"][key]
                if not np.isclose(float(saved["kd_minus_alone"]), delta, atol=1e-12, rtol=0):
                    raise ValueError("C paired delta differs")
    result = {
        "status": "passed",
        "smoke_only": smoke,
        "test_data_used": report["test_data_used"],
        "student_results": len(results),
        "completed_jobs": len(records),
        "metric_values_verified": verified_values,
        "reused_students": sum(r["reused"] for r in results),
        "full_summary_verified": not smoke,
        "current_sources_match_run": all(
            (R2 / name).is_file() and file_hash(R2 / name) == sha
            for name, sha in identity["source_code_hashes"].items()
        ),
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    result = verify(args.directory)
    (args.directory / "verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))
