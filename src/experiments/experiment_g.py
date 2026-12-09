"""Experiment G: one common six-axis gate, two CNN4 teachers, three TinyCNN sizes."""

import copy
import csv
import json
import uuid
from pathlib import Path

import numpy as np

from models import build_model
from models.base import PredictionCache, fit, predict
from preprocessing.kfall import WindowData, file_hash
from preprocessing.window_gate import (
    axis_statistics,
    fit_gate,
    pass_mask,
    save_gate_part,
    select_gated_threshold,
    whole_trial_scores,
)

from .experiment_0 import _mark, _restore_check, _write_json
from .experiment_e import Progress

R2 = Path(__file__).resolve().parents[1]
STUDENTS = ("tinycnn_f8", "tinycnn_f4", "tinycnn_f2")
TEACHERS = ("cnn4_6ch", "cnn4_9ch")
CONDITIONS = ("alone", *TEACHERS)
METRICS = ("trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec")


def validate_config(config):
    """Require D's protocol and the fixed G condition and gate definitions."""
    baseline = json.loads((R2 / "configs/experiment_d.json").read_text(encoding="utf-8"))
    for key in (
        "runtime",
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "models",
        "training",
        "evaluation",
        "prepared_dir",
        "preparation",
    ):
        if config[key] != baseline[key]:
            raise ValueError("G differs from D protocol: " + key)
    definition = {
        "teachers": list(TEACHERS),
        "students": list(STUDENTS),
        "student_features": "six_axis",
        "teacher_features": {"cnn4_6ch": "six_axis", "cnn4_9ch": "nine_channel"},
        "conditions": list(CONDITIONS),
    }
    gate = {
        "input_features": baseline["datasets"]["kfall"]["feature_sets"]["six_axis"],
        "acceleration_statistics": "max_minus_min",
        "gyroscope_statistics": "max_absolute",
        "operator": ">",
        "combination": "any_axis_or",
        "inner_group_folds": 3,
        "percentiles": [50, 75, 90, 95, 97.5, 99],
        "target_fall_trial_recall": 0.99,
        "fit_source": "outer_train_subjects_adl_windows_only",
        "empty_trial_prediction": "ADL",
    }
    if (
        config["experiments"] != {"enabled": ["G"], "definitions": {"G": definition}}
        or config["gate"] != gate
        or config["paths"]["output_root"] != "src/results/experiment_g"
        or config["reuse_policy"] != "no_trained_models_reused_initial_weights_only_if_verified"
    ):
        raise ValueError("Unsupported G condition or gate")


def plan(folds):
    """List per fold two teacher jobs and, for each student, initial and condition jobs."""
    if not folds or len(folds) != len(set(folds)) or not set(folds) <= set(range(5)):
        raise ValueError("G needs unique valid folds")
    jobs = []
    for fold in folds:
        for teacher in TEACHERS:
            jobs.append(
                {
                    "job_id": f"fold{fold}/teacher/{teacher}",
                    "role": "teacher",
                    "fold": fold,
                    "model": teacher,
                    "setting": teacher,
                    "features": "six_axis" if teacher.endswith("6ch") else "nine_channel",
                    "action": "train",
                }
            )
        for student in STUDENTS:
            jobs.append(
                {
                    "job_id": f"fold{fold}/initial/{student}",
                    "role": "initial",
                    "fold": fold,
                    "model": student,
                    "setting": student,
                    "features": "six_axis",
                    "action": "initialize",
                }
            )
            for condition in CONDITIONS:
                jobs.append(
                    {
                        "job_id": f"fold{fold}/student/{student}/{condition}",
                        "role": "student",
                        "fold": fold,
                        "model": student,
                        "setting": f"{student}|{condition}",
                        "condition": condition,
                        "features": "six_axis",
                        "action": "train",
                    }
                )
    return jobs


def verify_prepared_pair(six, nine):
    """The gate's six raw axes must identify the very same windows used by models."""
    if (
        six.folds != nine.folds
        or six.classes != nine.classes
        or six.windows.shape[:2] != nine.windows.shape[:2]
        or six.features != nine.features[:6]
        or not np.array_equal(six.trial_truth, nine.trial_truth)
    ):
        raise ValueError("KFall prepared protocols differ")
    for key in ("window_id", "trial_index", "label", "subject"):
        if not np.array_equal(six.index[key], nine.index[key]):
            raise ValueError("KFall prepared index differs: " + key)
    for start in range(0, len(six.windows), 4096):
        stop = min(start + 4096, len(six.windows))
        if not np.array_equal(six.windows[start:stop], nine.windows[start:stop, :, :6]):
            raise ValueError("KFall raw six-axis values differ")
    return {
        "status": "passed",
        "windows": len(six.windows),
        "six_dataset_id": six.summary["data_content_id"],
        "nine_dataset_id": nine.summary["data_content_id"],
    }


def completed(out, job, smoke):
    """Return a job's completion record after verifying its files, or None if not done."""
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["job"] != job:
        raise ValueError("G completed job changed")
    folder = (out / record["directory"]).resolve()
    if not folder.is_relative_to(out.resolve()):
        raise ValueError("G artifact outside run")
    needed = {
        "initial": {"initial.weights.h5"},
        "teacher": {
            "model.keras",
            "history.json",
            "train_probability.npz",
            "validation_probability.npz",
            "validation_predictions.npz",
            "thresholds.json",
            "metrics.json",
        },
        "student": {
            "model.keras",
            "history.json",
            "validation_predictions.npz",
            "thresholds.json",
            "metrics.json",
        },
    }[job["role"]]
    if not needed <= {Path(p).name for p in record["files"]}:
        raise ValueError("G completion artifact missing")
    if job["role"] != "initial" and (
        "validation_check_predictions.npz" if smoke else "test_predictions.npz"
    ) not in {Path(p).name for p in record["files"]}:
        raise ValueError("G evaluation artifact missing")
    for name, sha in record["files"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(folder) or file_hash(path) != sha:
            raise ValueError("G completed artifact changed: " + name)
    return record


def _smoke_selection(original, mask, count):
    """Balanced subset selected after fitting the gate; retain rejected examples."""
    positive = original.class_order.index(original.positive_class)
    picks = []
    for label in range(len(original.class_order)):
        passed = np.flatnonzero(mask & (original.labels == label))
        rejected = np.flatnonzero(~mask & (original.labels == label))
        quota = count // len(original.class_order) + int(label < count % len(original.class_order))
        if len(passed) < quota:
            raise ValueError("Too few gate-passing smoke windows in a class")
        picks.extend(passed[:quota])
        if len(rejected):
            picks.append(rejected[0])
    picks = np.sort(np.asarray(picks, dtype=np.int64))
    subset = {"kind": "G_smoke_balanced_after_gate", "count": count, "parent_part": original.part}
    view = WindowData(
        original.dataset,
        original.indices[picks],
        original.fold,
        original.features,
        original.normalization_source,
        original.part,
        subset,
    )
    if set(view.labels[mask[picks]].tolist()) != {0, positive}:
        raise ValueError("Smoke gate removed a learning class")
    return view, mask[picks]


def _gate_fold(config, six, nine, out, fold, smoke, options):
    """Fit or reload the fold's gate rule and pass masks; return views, masks, norm stats."""
    gate_dir = out / f"fold_{fold}" / "gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    six_channels = config["gate"]["input_features"]
    six_norm = six.fit_normalization(fold, six_channels)
    raw_train = six.view(fold, "train", six_channels, six_norm)
    rule_path = gate_dir / "rule.json"
    if rule_path.exists():
        rule = json.loads(rule_path.read_text(encoding="utf-8"))
        if rule["training_subjects"] != sorted(
            set(six.index["subject"][raw_train.indices].tolist())
        ):
            raise ValueError("G gate training subjects changed")
    else:
        rule, _ = fit_gate(
            raw_train, config["gate"]["percentiles"], config["gate"]["target_fall_trial_recall"]
        )
        _write_json(rule_path, rule)
    views, masks = {}, {}
    stats_by_profile = {
        name: nine.fit_normalization(fold, channels)
        for name, channels in config["datasets"]["kfall"]["feature_sets"].items()
    }
    for part in ("train", "validation") if smoke else ("train", "validation", "test"):
        raw = six.view(fold, part, six_channels, six_norm)
        original = nine.view(fold, part, six_channels, stats_by_profile["six_axis"])
        if not np.array_equal(raw.ids, original.ids):
            raise ValueError("G six/nine IDs differ within a fold")
        statistics = axis_statistics(six, raw.indices, raw.columns)
        mask = pass_mask(statistics, rule["thresholds"])
        path = gate_dir / f"{part}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if (
                    not np.array_equal(saved["window_id"], original.ids)
                    or not np.array_equal(saved["statistics"], statistics)
                    or not np.array_equal(saved["pass_mask"], mask)
                    or not np.array_equal(saved["thresholds"], rule["thresholds"])
                ):
                    raise ValueError("G saved gate mask changed")
        else:
            save_gate_part(path, original, statistics, rule["thresholds"], mask)
        if part != "test" and not set(original.labels[mask].tolist()) == {0, 1}:
            raise ValueError("G gate removed a learning class")
        if smoke:
            count = options.train_windows if part == "train" else options.validation_windows
            original, mask = _smoke_selection(original, mask, count)
            selected_path = gate_dir / f"smoke_{part}.npz"
            if selected_path.exists():
                with np.load(selected_path, allow_pickle=False) as saved:
                    if not np.array_equal(saved["window_id"], original.ids) or not np.array_equal(
                        saved["pass_mask"], mask
                    ):
                        raise ValueError("G smoke gate subset changed")
            else:
                np.savez_compressed(
                    selected_path,
                    window_id=original.ids,
                    trial_id=original.trial_ids,
                    label=original.labels,
                    trial_truth=original.trial_truth,
                    pass_mask=mask,
                )
        views[part], masks[part] = original, mask
    _write_json(
        gate_dir / "summary.json",
        {
            "rule": rule,
            "parts": {
                part: {
                    "windows": len(view),
                    "passed": int(masks[part].sum()),
                    "adl_passed": int(np.sum(masks[part] & (view.trial_truth == 0))),
                    "fall_passed": int(np.sum(masks[part] & (view.trial_truth == 1))),
                }
                for part, view in views.items()
            },
        },
    )
    return views, masks, stats_by_profile


def _result(
    model,
    folder,
    original_val,
    val_mask,
    original_eval,
    eval_mask,
    validation,
    evaluation,
    config,
    row,
    smoke,
):
    """Pick a gate-aware validation threshold, then score evaluation trials into row."""
    batch = config["training"]["batch_size"]
    model_id = file_hash(folder / "model.keras")
    val = predict(model, validation, batch)
    val.model_id = model_id
    val.save(folder / "validation_predictions.npz")
    threshold, candidates = select_gated_threshold(
        original_val, val_mask, val, config["evaluation"]["threshold_candidates"]
    )
    _write_json(
        folder / "thresholds.json",
        {"source": "validation", "selected": threshold, "candidates": candidates},
    )
    pred = _restore_check(model, folder / "model.keras", evaluation, batch)
    pred.model_id = model_id
    pred.save(folder / ("validation_check_predictions.npz" if smoke else "test_predictions.npz"))
    scores = whole_trial_scores(
        original_eval,
        eval_mask,
        pred,
        {"fixed": config["evaluation"]["fixed_threshold"], "selected": threshold},
    )
    for criterion, values in scores.items():
        row.update({f"{criterion}_{key}": value for key, value in values.items()})
    _write_json(folder / "metrics.json", row)
    return row


def _write_csv(path, rows):
    """Write rows as a UTF-8-BOM CSV; skip empty lists."""
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summaries(rows):
    """Return five-fold summaries per setting and per-fold paired student deltas."""
    summary, paired = [], []
    lookup = {(r["fold"], r["setting"]): r for r in rows}
    for setting in sorted({r["setting"] for r in rows}):
        setting_rows = sorted((r for r in rows if r["setting"] == setting), key=lambda r: r["fold"])
        if len(setting_rows) != 5:
            raise ValueError("G summary lacks five folds")
        for criterion in ("fixed", "selected"):
            entry = {"setting": setting, "criterion": criterion, "folds": 5}
            for metric in METRICS:
                values = [r[f"{criterion}_{metric}"] for r in setting_rows]
                entry[f"{metric}_mean"] = float(np.mean(values))
                entry[f"{metric}_sd"] = float(np.std(values, ddof=1))
            summary.append(entry)
    for student in STUDENTS:
        for left, right in (("alone", "cnn4_6ch"), ("alone", "cnn4_9ch"), ("cnn4_6ch", "cnn4_9ch")):
            for fold in range(5):
                for criterion in ("fixed", "selected"):
                    for metric in METRICS:
                        a = lookup[(fold, f"{student}|{left}")][f"{criterion}_{metric}"]
                        b = lookup[(fold, f"{student}|{right}")][f"{criterion}_{metric}"]
                        paired.append(
                            {
                                "student": student,
                                "comparison": f"{right}-{left}",
                                "fold": fold,
                                "criterion": criterion,
                                "metric": metric,
                                "left": a,
                                "right": b,
                                "delta": b - a,
                            }
                        )
    return summary, paired


def run(config, six, nine, out, options):
    """Per fold, apply the gate, then train teachers, initial states and students."""
    import keras

    jobs = plan(options.folds)
    (out / "completed").mkdir(exist_ok=True)
    progress = Progress(out, jobs, options.smoke, experiment="G")
    report = {
        "status": "running",
        "experiment": "G",
        "smoke_only": options.smoke,
        "test_data_used": not options.smoke,
        "planned_jobs": len(jobs),
        "completed_folds": [],
    }
    _write_json(out / "run.json", report)
    students, teachers = [], []
    features = config["datasets"]["kfall"]["feature_sets"]
    for fold in options.folds:
        originals, masks, normalizations = _gate_fold(
            config, six, nine, out, fold, options.smoke, options
        )

        def view(part, profile="six_axis"):
            """Gate-passing windows of a part, normalized for the given feature profile."""
            original = originals[part]
            return WindowData(
                nine,
                original.indices[masks[part]],
                fold,
                features[profile],
                normalizations[profile],
                part,
                original.subset,
            )

        train, validation = view("train"), view("validation")
        evaluation_part = "validation" if options.smoke else "test"
        training = copy.deepcopy(config["training"])
        if options.smoke:
            training["max_epochs"] = min(options.epochs, training["max_epochs"])
        seed = config["reproducibility"]["base_seed"] + fold
        caches = {}
        for job in (j for j in jobs if j["fold"] == fold):
            progress.job(job)
            record = completed(out, job, options.smoke)
            folder = out / record["directory"] if record else None
            if record is None:
                folder = out / f"fold_{fold}" / job["role"] / job["model"] / uuid.uuid4().hex[:8]
                model = build_model(
                    job["model"],
                    config,
                    train.shape
                    if job["role"] != "teacher"
                    else view("train", job["features"]).shape,
                    seed,
                )
                if job["role"] == "initial":
                    folder.mkdir(parents=True)
                    model.save_weights(folder / "initial.weights.h5")
                    record = _mark(out, job, folder, {})
                else:
                    role_train = (
                        train if job["role"] == "student" else view("train", job["features"])
                    )
                    role_val = (
                        validation
                        if job["role"] == "student"
                        else view("validation", job["features"])
                    )
                    initial = (
                        None
                        if job["role"] == "teacher"
                        else out / f"fold_{fold}" / "initial" / job["model"]
                    )
                    if initial is not None:
                        initial_records = list(
                            (out / "completed").glob(f"fold{fold}__initial__{job['model']}.json")
                        )
                        if len(initial_records) != 1:
                            raise ValueError("G student initial dependency missing")
                        initial_record = json.loads(initial_records[0].read_text(encoding="utf-8"))
                        initial = out / initial_record["directory"] / "initial.weights.h5"
                    teacher_cache = (
                        caches[job["condition"]]
                        if job["role"] == "student" and job["condition"] != "alone"
                        else None
                    )
                    result = fit(
                        model,
                        role_train,
                        role_val,
                        training,
                        folder,
                        initial_weights=initial,
                        teacher_predictions=teacher_cache,
                        seed=seed,
                        progress=progress.update,
                    )
                    if job["role"] == "teacher":
                        model.trainable = False
                        frozen = [w.copy() for w in model.get_weights()]
                        for part, source in (("train", role_train), ("validation", role_val)):
                            cache = predict(model, source, training["batch_size"])
                            cache.model_id = file_hash(result.model_path)
                            cache.save(folder / f"{part}_probability.npz")
                        if not all(
                            np.array_equal(a, b) for a, b in zip(frozen, model.get_weights())
                        ):
                            raise ValueError("G teacher weights changed during caching")
                    row = {
                        "run_id": out.name,
                        "experiment": "G",
                        "setting": job["setting"],
                        "fold": fold,
                        "weights_id": file_hash(result.model_path),
                        "parameters": model.count_params(),
                        "epochs": result.epochs,
                        "training_seconds": result.training_seconds,
                        "initial_weights_id": result.initial_weights_id,
                    }
                    row = _result(
                        model,
                        folder,
                        originals["validation"],
                        masks["validation"],
                        originals[evaluation_part],
                        masks[evaluation_part],
                        role_val,
                        view(evaluation_part, job["features"]),
                        config,
                        row,
                        options.smoke,
                    )
                    record = _mark(out, job, folder, {"result": row})
                del model
                keras.backend.clear_session()
            if job["role"] == "teacher":
                teacher_id = file_hash(folder / "model.keras")
                caches[job["model"]] = {}
                for part in ("train", "validation"):
                    cache = PredictionCache.load(folder / f"{part}_probability.npz")
                    expected = view(part, job["features"])
                    if (
                        cache.model_id != teacher_id
                        or cache.part != part
                        or not np.array_equal(cache.window_ids, expected.ids)
                        or not np.array_equal(cache.labels, expected.labels)
                    ):
                        raise ValueError("G teacher cache IDs differ")
                    caches[job["model"]][part] = cache
                teachers.append(record["result"])
            elif job["role"] == "student":
                students.append(record["result"])
            progress.update({"phase": "job_complete"})
        report["completed_folds"].append(fold)
        _write_csv(out / "student_fold_results.csv", students)
        _write_csv(out / "teacher_fold_results.csv", teachers)
        _write_json(out / "run.json", report)
    if len(students) != 9 * len(options.folds) or len(teachers) != 2 * len(options.folds):
        raise ValueError("G result count differs")
    for role, rows in (("student", students), ("teacher", teachers)):
        for criterion in ("fixed", "selected"):
            _write_csv(
                out / f"{role}_results_{criterion}.csv",
                [
                    {
                        "setting": r["setting"],
                        "fold": r["fold"],
                        **{m: r[f"{criterion}_{m}"] for m in METRICS},
                        "tu": r[f"{criterion}_threshold"],
                    }
                    for r in rows
                ],
            )
    if not options.smoke:
        summary, paired = _summaries(students)
        _write_csv(out / "summary.csv", summary)
        _write_csv(out / "paired_differences.csv", paired)
    report.update(
        status="passed",
        student_results=len(students),
        teacher_results=len(teachers),
        full_summary_generated=not options.smoke,
    )
    _write_json(out / "run.json", report)
    progress.update({"status": "passed", "phase": "finished"})
    return report
