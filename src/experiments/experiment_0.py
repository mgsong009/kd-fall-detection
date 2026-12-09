"""Experiment 0: one teacher, one shared initial state, alone/KD per fold."""

import copy
import csv
import json
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from models import build_model
from models.base import PredictionCache, fit, predict, score_predictions, select_threshold
from preprocessing.kfall import file_hash


def make_plan(config, fold_ids, approved_reuse=None):
    """Build per-fold jobs: one teacher, one shared initial state and alone/distilled students."""
    if approved_reuse:
        raise NotImplementedError(
            "R2 legacy reuse requires the separate equivalence/migration gate"
        )
    definition = config["experiments"]["definitions"]["0"]
    if (
        set(definition["student_modes"]) != {"alone", "distilled"}
        or len(definition["student_modes"]) != 2
        or not fold_ids
        or len(set(fold_ids)) != len(fold_ids)
    ):
        raise ValueError("Experiment 0 needs unique folds and paired alone/distilled students")
    jobs = []
    for fold in fold_ids:
        teacher, initial = f"fold{fold}/teacher", f"fold{fold}/initial"

        def job(job_id, role, profile_role, **dependencies):
            """Return one job record for the current fold."""
            profile = definition[profile_role]
            return {
                "job_id": job_id,
                "experiment": "0",
                "fold": fold,
                "role": role,
                "setting": profile["model"],
                "model": profile["model"],
                "input_profile": copy.deepcopy(profile),
                "initial_job": None,
                "teacher_job": None,
                "action": "initialize" if role == "initial" else "train",
                "source_reference": None,
                **dependencies,
            }

        jobs.extend([job(teacher, "teacher", "teacher"), job(initial, "initial", "student")])
        for mode in definition["student_modes"]:
            jobs.append(
                job(
                    f"fold{fold}/{mode}",
                    "student",
                    "student",
                    mode=mode,
                    setting=definition["student"]["model"] + "|" + mode,
                    initial_job=initial,
                    teacher_job=teacher if mode == "distilled" else None,
                )
            )
    return jobs


def _write_json(path, value):
    """Write strict JSON atomically through a temporary file in the same directory."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def _completed(out, job):
    """Return the verified completion record of a job, or None if it has not run yet."""
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["job"] != job:
        raise ValueError("Completed job identity differs")
    required = {
        "initial": {"initial.weights.h5"},
        "teacher": {
            "model.keras",
            "history.json",
            "train_probability.npz",
            "validation_probability.npz",
        },
        "student": {
            "model.keras",
            "history.json",
            "validation_predictions.npz",
            "thresholds.json",
            "metrics.json",
        },
    }[job["role"]]
    if not required <= {Path(name).name for name in record["files"]}:
        raise ValueError("Required completion artifacts are missing")
    if job["role"] == "student" and (
        record["result"]["fold"] != job["fold"]
        or not record["result"]["setting"].endswith("|" + job["mode"])
        or not all(
            record.get(k) is True
            for k in [
                "shared_initialization_verified",
                "teacher_frozen_verified",
                "save_restore_verified",
            ]
        )
    ):
        raise ValueError("Completed student result or invariants differ")
    for relative, expected in record["files"].items():
        path = (out / relative).resolve()
        if not path.is_relative_to(out.resolve()) or file_hash(path) != expected:
            raise ValueError("Completed artifact changed: " + relative)
    return record


def _mark(out, job, directory, details):
    """Write a completion marker with the job, its directory and file hashes."""
    record = {
        "job": job,
        "directory": directory.relative_to(out).as_posix(),
        "files": {
            p.relative_to(out).as_posix(): file_hash(p) for p in directory.rglob("*") if p.is_file()
        },
        **details,
    }
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    _write_json(marker, record)
    return record


def _restore_check(model, path, view, batch_size):
    """Predict with the model and its saved copy; raise unless they match, else return."""
    import keras

    expected = predict(model, view, batch_size)
    restored = keras.models.load_model(path, compile=False)
    actual = predict(restored, view, batch_size)
    if not np.array_equal(expected.window_ids, actual.window_ids) or not np.allclose(
        expected.probabilities, actual.probabilities, rtol=0, atol=1e-6
    ):
        raise ValueError("Saved/restored predictions differ")
    return expected


def _run_fold(config, dataset, out, fold, jobs, options):
    """Train or resume one fold: teacher and its cached probabilities, then both students."""
    import keras

    definition = config["experiments"]["definitions"]["0"]
    teacher_name = definition["teacher"]["model"]
    student_name = definition["student"]["model"]
    channels = {
        role: config["datasets"]["kfall"]["feature_sets"][definition[role]["features"]]
        for role in ["teacher", "student"]
    }
    seed = config["reproducibility"]["base_seed"] + fold
    batch_size = config["training"]["batch_size"]
    training_config = copy.deepcopy(config["training"])
    if options.smoke:
        training_config["max_epochs"] = min(options.epochs, training_config["max_epochs"])
    normalization = {role: dataset.fit_normalization(fold, channels[role]) for role in channels}
    count = {"train": options.train_windows, "validation": options.validation_windows}

    def view(part, role):
        """Balanced fold view with the role's channels; truncated in smoke mode."""
        return dataset.view(
            fold,
            part,
            channels[role],
            normalization[role],
            count=count[part] if options.smoke else None,
            balanced_only=True,
        )

    train, validation = view("train", "teacher"), view("validation", "teacher")
    teacher_job = next(j for j in jobs if j["role"] == "teacher")
    teacher_done = _completed(out, teacher_job)
    if teacher_done is None:
        directory = out / f"fold_{fold}" / "teachers" / uuid.uuid4().hex[:8]
        model = build_model(teacher_name, config, train.shape, seed)
        result = fit(model, train, validation, training_config, directory, seed=seed)
        model.trainable = False
        frozen = [w.copy() for w in model.get_weights()]
        started = time.perf_counter()
        cache = predict(model, train, batch_size)
        cache.model_id = file_hash(result.model_path)
        cache.save(directory / "train_probability.npz")
        vc = _restore_check(model, directory / "model.keras", validation, batch_size)
        vc.model_id = file_hash(result.model_path)
        vc.save(directory / "validation_probability.npz")
        if not all(np.array_equal(a, b) for a, b in zip(frozen, model.get_weights())):
            raise ValueError("Teacher weights or BatchNorm state changed")
        teacher_done = _mark(
            out,
            teacher_job,
            directory,
            {
                "history": result.history,
                "cache_seconds": time.perf_counter() - started,
                "teacher_frozen": True,
                "restore_verified": True,
            },
        )
        del result, model, cache, vc, frozen
        keras.backend.clear_session()
    teacher_dir = out / teacher_done["directory"]
    train_cache = PredictionCache.load(teacher_dir / "train_probability.npz")
    val_cache = PredictionCache.load(teacher_dir / "validation_probability.npz")
    teacher_hash = file_hash(teacher_dir / "model.keras")
    if train_cache.model_id != teacher_hash or val_cache.model_id != teacher_hash:
        raise ValueError("Teacher cache belongs to another model")
    train, validation = view("train", "student"), view("validation", "student")
    initial_job = next(j for j in jobs if j["role"] == "initial")
    initial_done = _completed(out, initial_job)
    if initial_done is None:
        directory = out / f"fold_{fold}" / "initial_weights" / uuid.uuid4().hex[:8]
        directory.mkdir(parents=True)
        model = build_model(student_name, config, train.shape, seed)
        model.save_weights(directory / "initial.weights.h5")
        initial_done = _mark(out, initial_job, directory, {})
        del model
        keras.backend.clear_session()
    initial_path = out / initial_done["directory"] / "initial.weights.h5"
    evaluation = (
        validation
        if options.smoke
        else dataset.view(fold, "test", channels["student"], normalization["student"])
    )
    results = []
    for job in (j for j in jobs if j["role"] == "student"):
        done = _completed(out, job)
        if done is None:
            directory = out / f"fold_{fold}" / "students" / job["mode"] / uuid.uuid4().hex[:8]
            model = build_model(student_name, config, train.shape, seed)
            model.load_weights(initial_path)
            initial = [w.copy() for w in model.get_weights()]
            result = fit(
                model,
                train,
                validation,
                training_config,
                directory,
                initial_weights=initial_path,
                teacher_predictions={"train": train_cache, "validation": val_cache}
                if job["mode"] == "distilled"
                else None,
                seed=seed,
            )
            validation_prediction = predict(model, validation, batch_size)
            decision = select_threshold(validation_prediction, config["evaluation"])
            prediction = _restore_check(model, directory / "model.keras", evaluation, batch_size)
            thresholds = {
                "fixed": config["evaluation"]["fixed_threshold"],
                "selected": decision.threshold,
            }
            scores = score_predictions(prediction, thresholds, config["classes"]["positive"])
            validation_prediction.model_id = prediction.model_id = file_hash(result.model_path)
            validation_prediction.save(directory / "validation_predictions.npz")
            prediction.save(
                directory
                / ("validation_check_predictions.npz" if options.smoke else "test_predictions.npz")
            )
            _write_json(
                directory / "thresholds.json",
                {
                    "source": "validation",
                    "selected": decision.threshold,
                    "candidates": decision.candidates,
                },
            )
            row = {
                "run_id": out.name,
                "experiment": "0",
                "setting": definition["student"]["model"] + "|" + job["mode"],
                "fold": fold,
                "dataset_id": dataset.summary["data_content_id"],
                "split_id": dataset.summary["split_id"],
                "normalization_id": dataset.summary["normalization_id"],
                "weights_id": file_hash(directory / "model.keras"),
                "parameters": model.count_params(),
                "epochs": result.epochs,
                "training_seconds": result.training_seconds,
            }
            for prefix, values in scores.items():
                row.update({prefix + "_" + key: value for key, value in values.items()})
            if file_hash(teacher_dir / "model.keras") != teacher_hash:
                raise ValueError("Teacher model file changed")
            _write_json(directory / "metrics.json", row)
            probe = build_model(student_name, config, train.shape, seed)
            probe.load_weights(initial_path)
            if not all(np.array_equal(a, b) for a, b in zip(initial, probe.get_weights())):
                raise ValueError("Student initial weights differed")
            done = _mark(
                out,
                job,
                directory,
                {
                    "result": row,
                    "initial_weights_id": result.initial_weights_id,
                    "shared_initialization_verified": True,
                    "teacher_frozen_verified": True,
                    "save_restore_verified": True,
                },
            )
            del model, probe, result, initial, prediction, validation_prediction
            keras.backend.clear_session()
        results.append(done["result"])
    return results


def _write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _summarize(results, fold_ids):
    """Complete paired fold results only; sample SD and KD minus alone."""
    metrics = ["trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec"]
    settings = sorted({row["setting"] for row in results})
    expected = set(fold_ids)
    if len(expected) < 2 or len(results) != len(expected) * 2:
        raise ValueError("A full paired fold set is required for summary")
    summary, differences, comparison = [], [], []
    for setting in settings:
        rows = sorted(
            [row for row in results if row["setting"] == setting], key=lambda row: row["fold"]
        )
        if len(rows) != len(expected) or {row["fold"] for row in rows} != expected:
            raise ValueError("Missing or duplicate fold in summary")
        for criterion in ["fixed", "selected"]:
            item = {
                "setting": setting,
                "criterion": criterion,
                "folds": len(rows),
                "parameters": rows[0]["parameters"],
                "training_seconds_total": sum(row["training_seconds"] for row in rows),
            }
            for metric in metrics:
                values = [row[criterion + "_" + metric] for row in rows]
                item[metric + "_mean"] = float(np.mean(values))
                item[metric + "_sd"] = float(np.std(values, ddof=1))
            summary.append(item)
    alone = {row["fold"]: row for row in results if row["setting"].endswith("|alone")}
    kd = {row["fold"]: row for row in results if row["setting"].endswith("|distilled")}
    if set(alone) != expected or set(kd) != expected:
        raise ValueError("Unpaired alone/distilled folds")
    for criterion in ["fixed", "selected"]:
        for metric in metrics:
            deltas = []
            for fold in sorted(expected):
                delta = kd[fold][criterion + "_" + metric] - alone[fold][criterion + "_" + metric]
                deltas.append(delta)
                differences.append(
                    {
                        "fold": fold,
                        "criterion": criterion,
                        "metric": metric,
                        "alone": alone[fold][criterion + "_" + metric],
                        "distilled": kd[fold][criterion + "_" + metric],
                        "kd_minus_alone": delta,
                    }
                )
            comparison.append(
                {
                    "criterion": criterion,
                    "metric": metric,
                    "mean_delta": float(np.mean(deltas)),
                    "sd_delta": float(np.std(deltas, ddof=1)),
                    "improved_folds": sum(value > 0 for value in deltas),
                    "tied_folds": sum(value == 0 for value in deltas),
                    "worse_folds": sum(value < 0 for value in deltas),
                }
            )
    return summary, differences, comparison


def _save_results(out, results, config, full_folds=None):
    """Write per-fold CSVs; with full_folds, also summaries, paired differences and timing."""
    _write_csv(out / "fold_results.csv", results, config["artifacts"]["result_columns"])
    for criterion in ["fixed", "selected"]:
        fields = [
            "setting",
            "fold",
            "trial_sens",
            "trial_spec",
            "trial_gmean",
            "win_sens",
            "win_spec",
            "tu",
        ]
        rows = [
            {
                "setting": row["setting"],
                "fold": row["fold"],
                "tu": row[criterion + "_threshold"],
                **{metric: row[criterion + "_" + metric] for metric in fields[2:-1]},
            }
            for row in results
        ]
        _write_csv(out / f"results_{criterion}.csv", rows, fields)
    if full_folds is not None:
        for name, rows in zip(
            ["summary", "paired_differences", "comparison_summary"], _summarize(results, full_folds)
        ):
            _write_csv(out / f"{name}.csv", rows, list(rows[0]))
        timing = []
        for marker in (out / "completed").glob("*.json"):
            record = json.loads(marker.read_text(encoding="utf-8"))
            job = record["job"]
            if job["role"] == "initial":
                continue
            history = json.loads(
                (out / record["directory"] / "history.json").read_text(encoding="utf-8")
            )
            parameters = (
                record["result"]["parameters"]
                if job["role"] == "student"
                else config["models"][job["model"]]["audit_parameters"]
            )
            timing.append(
                {
                    "fold": job["fold"],
                    "setting": job["setting"],
                    "role": job["role"],
                    "parameters": parameters,
                    "epochs": history["epochs"],
                    "training_seconds": history["seconds"],
                    "cache_seconds": record.get("cache_seconds", 0.0),
                }
            )
        _write_csv(
            out / "timing.csv",
            sorted(timing, key=lambda row: (row["fold"], row["setting"])),
            list(timing[0]),
        )


def run(plan, dataset, output_dir, options):
    """Run the plan fold by fold, resuming completed jobs; record the outcome in run.json."""
    config = options.config
    folds = sorted({job["fold"] for job in plan})
    if plan != make_plan(config, folds):
        raise ValueError("Execution plan differs from the configured experiment")
    out = Path(output_dir)
    (out / "completed").mkdir(exist_ok=True)
    results = []
    report = {
        "status": "running",
        "experiment": "0",
        "smoke_only": options.smoke,
        "test_data_used": not options.smoke,
        "completed_folds": [],
        "planned_jobs": len(plan),
    }
    try:
        for fold in sorted({j["fold"] for j in plan}):
            results.extend(
                _run_fold(
                    config, dataset, out, fold, [j for j in plan if j["fold"] == fold], options
                )
            )
            report["completed_folds"].append(fold)
            print(f"R2 experiment 0 fold {fold}: both settings completed", flush=True)
        if len(results) != sum(j["role"] == "student" for j in plan) or len(
            {(r["fold"], r["setting"]) for r in results}
        ) != len(results):
            raise ValueError("Results missing or duplicated")
        full_folds = None if options.smoke else dataset.folds
        if full_folds is not None and set(folds) != set(full_folds):
            raise ValueError("Full summary requires every configured fold")
        _save_results(out, results, config, full_folds)
        report.update(
            status="passed",
            result_rows=len(results),
            results=results,
            full_summary_generated=full_folds is not None,
        )
    except (Exception, KeyboardInterrupt) as error:
        report.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=str(error),
        )
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    _write_json(out / "run.json", report)
    return report
