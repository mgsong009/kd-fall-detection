"""Verify an R2 run independently, without legacy code or legacy outputs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from experiments.experiment_0 import _completed
from models.base import PredictionCache
from preprocessing.kfall import file_hash, load


def rates(truth, predicted):
    truth = np.asarray(truth) == 1
    predicted = np.asarray(predicted, dtype=bool)
    if not truth.any() or truth.all():
        raise ValueError("Both classes required")
    return float(predicted[truth].mean()), float((~predicted[~truth]).mean())


def independent_score(cache, threshold):
    p = cache.probabilities[:, cache.class_order.index("FALL")]
    groups = {}
    for tid, prob, truth in zip(cache.trial_ids, p, cache.trial_truth):
        if int(tid) in groups and groups[int(tid)][1] != int(truth):
            raise ValueError("Conflicting trial label")
        previous = groups.get(int(tid), (-1, int(truth)))
        groups[int(tid)] = (max(previous[0], float(prob)), int(truth))
    ts, tp = zip(*[(truth, prob > threshold) for prob, truth in groups.values()])
    sens, spec = rates(ts, tp)
    ws, wp = rates(cache.labels, p > threshold)
    return {
        "threshold": threshold,
        "trial_sens": sens,
        "trial_spec": spec,
        "trial_gmean": float(np.sqrt(sens * spec)),
        "win_sens": ws,
        "win_spec": wp,
    }


def verify(directory, prepared_directory=None, reader_source=None):
    out = Path(directory).resolve()
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    report = read(out / "run.json")
    config = read(out / "config.json")
    identity = read(out / "identity.json")
    if report["status"] != "passed":
        raise ValueError("Run is incomplete")
    from run import load_config

    current = load_config(R2 / "configs/experiment_0.json")
    protocol = {
        key: config[key] for key in ["datasets", "preprocessing", "reproducibility", "classes"]
    }
    prepared = (
        Path(prepared_directory).resolve()
        if prepared_directory
        else (R2 / "configs" / current["prepared_dir"]).resolve()
    )
    reader = load
    if reader_source is not None:
        import importlib.util

        source = Path(reader_source).resolve()
        if source != (R2 / "preprocessing/kfall.py").resolve() and not source.is_relative_to(
            (R2 / "results").resolve()
        ):
            raise ValueError("Historical reader must be a preserved R2 result source")
        summary = read(prepared / "summary.json")
        if file_hash(source) != summary.get("preparation_code_sha256"):
            raise ValueError("Historical reader does not match preparation identity")
        spec = importlib.util.spec_from_file_location("verified_historical_kfall", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reader = module.load
    data = reader(prepared, protocol)
    pinned = config.get("prepared_identity", {})
    for key in [
        "data_content_id",
        "windows_sha256",
        "index_sha256",
        "split_id",
        "normalization_id",
    ]:
        if key in pinned and pinned[key] != data.summary[key]:
            raise ValueError("Historical scientific input differs: " + key)

    def check_annotations(cache, part, fold):
        definition = config["experiments"]["definitions"]["0"]["student"]
        features = config["datasets"]["kfall"]["feature_sets"][definition["features"]]
        count = (
            identity[part + "_windows"]
            if report["smoke_only"] and part in ["train", "validation"]
            else None
        )
        view = data.view(
            fold,
            part,
            features,
            data.fit_normalization(fold, features),
            count=count,
            balanced_only=True,
        )
        for actual, expected in [
            (cache.window_ids, view.ids),
            (cache.labels, view.labels),
            (cache.trial_ids, view.trial_ids),
            (cache.trial_truth, view.trial_truth),
        ]:
            np.testing.assert_array_equal(actual, expected)
        if (
            cache.dataset_id != data.summary["data_content_id"]
            or cache.split_id != data.summary["split_id"]
        ):
            raise ValueError("Prediction dataset source differs")

    records = {}
    for path in (out / "completed").glob("*.json"):
        job = read(path)["job"]
        record = _completed(out, job)
        records[(job["fold"], job.get("mode", job["role"]))] = record
    expected = set(report["completed_folds"])
    if len(records) != 4 * len(expected):
        raise ValueError("Missing completion jobs")
    metric_count = 0
    for fold in sorted(expected):
        initial = records[(fold, "initial")]
        initial_hash = file_hash(out / initial["directory"] / "initial.weights.h5")
        teacher = records[(fold, "teacher")]
        teacher_hash = file_hash(out / teacher["directory"] / "model.keras")
        for part in ["train", "validation"]:
            cache = PredictionCache.load(out / teacher["directory"] / (part + "_probability.npz"))
            if cache.model_id != teacher_hash or cache.fold != fold or cache.part != part:
                raise ValueError("Teacher cache source differs")
            check_annotations(cache, part, fold)
        for mode in ["alone", "distilled"]:
            record = records[(fold, mode)]
            folder = out / record["directory"]
            if record["initial_weights_id"] != initial_hash:
                raise ValueError("Student initial state differs")
            val = PredictionCache.load(folder / "validation_predictions.npz")
            check_annotations(val, "validation", fold)
            threshold = read(folder / "thresholds.json")
            table = [
                independent_score(val, t) for t in config["evaluation"]["threshold_candidates"]
            ]
            selected = max(table, key=lambda row: (row["trial_gmean"], -row["threshold"]))[
                "threshold"
            ]
            if threshold["source"] != "validation" or threshold["selected"] != selected:
                raise ValueError("Validation threshold differs")
            evaluation = PredictionCache.load(
                folder
                / (
                    "validation_check_predictions.npz"
                    if report["smoke_only"]
                    else "test_predictions.npz"
                )
            )
            if evaluation.part != ("validation" if report["smoke_only"] else "test"):
                raise ValueError("Evaluation data part differs")
            check_annotations(evaluation, evaluation.part, fold)
            model_hash = file_hash(folder / "model.keras")
            if val.model_id != model_hash or evaluation.model_id != model_hash:
                raise ValueError("Student prediction source differs")
            for criterion, t in [
                ("fixed", config["evaluation"]["fixed_threshold"]),
                ("selected", selected),
            ]:
                score = independent_score(evaluation, t)
                for name, value in score.items():
                    if not np.isclose(
                        value, record["result"][criterion + "_" + name], rtol=0, atol=1e-12
                    ):
                        raise ValueError("Metric differs: " + criterion + "_" + name)
                    metric_count += 1
    source_match = all(
        file_hash(R2 / name) == sha for name, sha in identity["source_code_hashes"].items()
    )
    return {
        "status": "passed",
        "run_directory": str(out),
        "folds": len(expected),
        "completed_jobs": len(records),
        "metric_cells_verified": metric_count,
        "smoke_only": report["smoke_only"],
        "legacy_dependencies": False,
        "current_sources_match_run": source_match,
        "trial_csv_byte_hash_matches_historical": pinned.get(
            "trials_sha256", data.summary["trials_sha256"]
        )
        == data.summary["trials_sha256"],
        "prepared_directory": str(prepared),
        "reader_source": str(reader_source)
        if reader_source
        else str(R2 / "preprocessing/kfall.py"),
        "note": "Stored outputs are verified; this does not claim a new training run or recover all historical learning sources.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--reader-source", type=Path)
    args = parser.parse_args()
    report = verify(args.run_directory, args.prepared_dir, args.reader_source)
    if args.report:
        if args.report.exists():
            raise FileExistsError("Verification reports are not overwritten")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
