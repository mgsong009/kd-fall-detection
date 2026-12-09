"""KFall LSTM/Transformer teacher study with the shared R2 fit and scoring code."""

import copy
import shutil
import uuid
from pathlib import Path

import numpy as np

from models import build_model
from models.base import PredictionCache, fit, predict, score_predictions, select_threshold
from preprocessing.kfall import file_hash

from .experiment_0 import _mark, _restore_check, _write_csv, _write_json
from .experiment_e import Progress, checked_source, read

R2 = Path(__file__).resolve().parents[1]
TEACHERS = ("lstm_6ch", "lstm_9ch", "transformer_6ch", "transformer_9ch")
CONDITIONS = ("alone", *TEACHERS)
METRICS = ("trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec")
STUDENT = "tinycnn_f8"


def validate_config(config):
    """Require D's protocol, E's student data and the four sequence teacher profiles."""
    d = read(R2 / "configs/experiment_d.json")
    e = read(R2 / "configs/experiment_e.json")
    for key in (
        "runtime",
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "training",
        "evaluation",
        "prepared_dir",
        "preparation",
    ):
        if config[key] != d[key]:
            raise ValueError("F must preserve D protocol: " + key)
    if config["student_prepared_dir"] != e["student_prepared_dir"]:
        raise ValueError("F student prepared data differs from E")
    if any(config["models"][name] != d["models"][name] for name in d["models"]):
        raise ValueError("F changed an existing model profile")
    expected = {
        "teachers": list(TEACHERS),
        "student": STUDENT,
        "student_features": "six_axis",
        "teacher_features": {
            name: "six_axis" if name.endswith("6ch") else "nine_channel" for name in TEACHERS
        },
        "conditions": list(CONDITIONS),
    }
    if (
        config["experiments"] != {"enabled": ["F"], "definitions": {"F": expected}}
        or config["paths"]["output_root"] != "src/results/experiment_f"
        or config["reuse_policy"] != "verified_E_f8_alone_and_initial_only"
    ):
        raise ValueError("Unsupported F comparison")
    for name in TEACHERS:
        profile = config["models"][name]
        family = "lstm" if name.startswith("lstm") else "transformer"
        if profile["family"] != family or profile["audit_parameters"] <= 0:
            raise ValueError("F teacher model profile differs")
    for a, b in (("lstm_6ch", "lstm_9ch"), ("transformer_6ch", "transformer_9ch")):
        p, q = (dict(config["models"][name]) for name in (a, b))
        p.pop("audit_parameters")
        q.pop("audit_parameters")
        if p != q:
            raise ValueError("F teacher input variants changed architecture")


def plan(folds, reuse=False):
    """List per fold four teacher jobs, the f8 initial state and five student conditions."""
    if not folds or len(folds) != len(set(folds)) or not set(folds) <= set(range(5)):
        raise ValueError("F needs unique valid folds")
    jobs = []
    for fold in folds:
        for teacher in TEACHERS:
            jobs.append(
                {
                    "job_id": f"fold{fold}/teacher/{teacher}",
                    "fold": fold,
                    "role": "teacher",
                    "model": teacher,
                    "setting": teacher,
                    "features": "six_axis" if teacher.endswith("6ch") else "nine_channel",
                    "action": "train",
                }
            )
        jobs.append(
            {
                "job_id": f"fold{fold}/initial/{STUDENT}",
                "fold": fold,
                "role": "initial",
                "model": STUDENT,
                "setting": STUDENT,
                "features": "six_axis",
                "action": "reuse" if reuse else "initialize",
            }
        )
        for condition in CONDITIONS:
            jobs.append(
                {
                    "job_id": f"fold{fold}/student/{STUDENT}/{condition}",
                    "fold": fold,
                    "role": "student",
                    "model": STUDENT,
                    "setting": f"{STUDENT}|{condition}",
                    "condition": condition,
                    "features": "six_axis",
                    "action": "reuse" if reuse and condition == "alone" else "train",
                }
            )
    return jobs


def review_reuse(config, six_data, nine_data):
    """Verify the passed E run and KFall six/nine identity; return E f8 artifacts to reuse."""
    source = (R2.parent / config["reuse_sources"]["E"]).resolve()
    if (
        source.parent != R2 / "results/experiment_e"
        or read(source / "run.json")["status"] != "passed"
    ):
        raise ValueError("F E source run is not a passed full run")
    old = read(source / "config.json")
    for key in ("training", "evaluation", "classes", "reproducibility", "preprocessing"):
        if old[key] != config[key]:
            raise ValueError("F E reuse protocol differs: " + key)
    if (
        six_data.summary["data_content_id"] != nine_data.summary["data_content_id"]
        or six_data.summary["split_id"] != nine_data.summary["split_id"]
        or not np.array_equal(six_data.index["window_id"], nine_data.index["window_id"])
        or not np.array_equal(six_data.index["label"], nine_data.index["label"])
    ):
        raise ValueError("F six/nine KFall identities differ")
    for start in range(0, len(six_data.windows), 4096):
        stop = min(start + 4096, len(six_data.windows))
        if not np.array_equal(six_data.windows[start:stop], nine_data.windows[start:stop, :, :6]):
            raise ValueError("F six/nine KFall sensor values differ")
    review = {"source": str(source), "folds": {}}
    for fold in range(5):
        stats = six_data.fit_normalization(
            fold, config["datasets"]["kfall"]["feature_sets"]["six_axis"]
        )
        items = {}
        for role, suffix in (
            ("initial", f"fold{fold}__initial__{STUDENT}.json"),
            ("alone", f"fold{fold}__student__{STUDENT}__alone.json"),
        ):
            folder, marker, reference = checked_source(source, suffix)
            if marker["job"]["fold"] != fold:
                raise ValueError("F E reused fold differs")
            if role == "alone":
                row = marker["result"]
                if (
                    row["dataset_id"] != six_data.summary["data_content_id"]
                    or row["split_id"] != six_data.summary["split_id"]
                    or row["normalization_id"] != stats["normalization_id"]
                    or row["setting"] != f"{STUDENT}|alone"
                ):
                    raise ValueError("F E standalone baseline differs")
            items[role] = reference
        _, initial, _ = checked_source(source, f"fold{fold}__initial__{STUDENT}.json")
        _, alone, _ = checked_source(source, f"fold{fold}__student__{STUDENT}__alone.json")
        initial_file = next(
            name for name in initial["files"] if name.endswith("/initial.weights.h5")
        )
        if alone["initial_weights_id"] != initial["files"][initial_file]:
            raise ValueError("F E baseline initial weights differ")
        review["folds"][str(fold)] = items
    return review


def completed(out, job, smoke):
    """Return a job's completion record after verifying its files, or None if not done."""
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    if not marker.exists():
        return None
    record = read(marker)
    if record["job"] != job:
        raise ValueError("F completed job identity changed")
    required = (
        {"initial.weights.h5"}
        if job["role"] == "initial"
        else {
            "model.keras",
            "history.json",
            "train_probability.npz",
            "validation_predictions.npz",
            "thresholds.json",
            "metrics.json",
            "validation_check_predictions.npz" if smoke else "test_predictions.npz",
        }
        if job["role"] == "teacher"
        else {
            "model.keras",
            "history.json",
            "validation_predictions.npz",
            "thresholds.json",
            "metrics.json",
            "validation_check_predictions.npz" if smoke else "test_predictions.npz",
        }
    )
    if not required <= {Path(name).name for name in record["files"]}:
        raise ValueError("F completed artifact missing")
    folder = (out / record["directory"]).resolve()
    if not folder.is_relative_to(out.resolve()):
        raise ValueError("F completed directory outside run")
    for name, sha in record["files"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(folder) or file_hash(path) != sha:
            raise ValueError("F completed artifact changed: " + name)
    return record


def _record_prediction(model, view, batch, path, model_id):
    cache = predict(model, view, batch)
    cache.model_id = model_id
    cache.save(path)
    return cache


def _evaluate(model, folder, validation, evaluation, config, row, smoke):
    """Select a validation threshold, score the evaluation set and write metrics into row."""
    model_id = file_hash(folder / "model.keras")
    batch = config["training"]["batch_size"]
    val = _record_prediction(
        model, validation, batch, folder / "validation_predictions.npz", model_id
    )
    decision = select_threshold(val, config["evaluation"])
    target = _record_prediction(
        model,
        evaluation,
        batch,
        folder / ("validation_check_predictions.npz" if smoke else "test_predictions.npz"),
        model_id,
    )
    _restore_check(model, folder / "model.keras", evaluation, batch)
    scores = score_predictions(
        target,
        {"fixed": config["evaluation"]["fixed_threshold"], "selected": decision.threshold},
        config["classes"]["positive"],
    )
    row.update(weights_id=model_id, parameters=model.count_params())
    for criterion, values in scores.items():
        row.update({criterion + "_" + key: value for key, value in values.items()})
    _write_json(
        folder / "thresholds.json",
        {"source": "validation", "selected": decision.threshold, "candidates": decision.candidates},
    )
    _write_json(folder / "metrics.json", row)
    return row


def _summary(rows, conditions, comparisons):
    """Return per-condition five-fold summaries plus paired and aggregate deltas."""
    lookup = {(r["fold"], r["setting"]): r for r in rows}
    if len(lookup) != len(conditions) * 5:
        raise ValueError("F summary needs five folds per condition")
    summaries, paired, aggregate = [], [], []
    for condition in conditions:
        for criterion in ("fixed", "selected"):
            for metric in METRICS:
                values = [lookup[fold, condition][criterion + "_" + metric] for fold in range(5)]
                summaries.append(
                    {
                        "setting": condition,
                        "criterion": criterion,
                        "metric": metric,
                        "mean": float(np.mean(values)),
                        "sd": float(np.std(values, ddof=1)),
                        "folds": 5,
                    }
                )
    for left, right in comparisons:
        for criterion in ("fixed", "selected"):
            for metric in METRICS:
                deltas = []
                for fold in range(5):
                    delta = (
                        lookup[fold, right][criterion + "_" + metric]
                        - lookup[fold, left][criterion + "_" + metric]
                    )
                    deltas.append(delta)
                    paired.append(
                        {
                            "comparison": right + "-" + left,
                            "criterion": criterion,
                            "metric": metric,
                            "fold": fold,
                            "delta": delta,
                        }
                    )
                aggregate.append(
                    {
                        "comparison": right + "-" + left,
                        "criterion": criterion,
                        "metric": metric,
                        "mean_delta": float(np.mean(deltas)),
                        "sd_delta": float(np.std(deltas, ddof=1)),
                        "improved_folds": sum(v > 0 for v in deltas),
                        "tied_folds": sum(v == 0 for v in deltas),
                        "worse_folds": sum(v < 0 for v in deltas),
                    }
                )
    return summaries, paired, aggregate


def save_results(out, teachers, students, full):
    """Write teacher and student per-fold CSVs; with full, also summaries and deltas."""
    for label, rows in (("teacher", teachers), ("student", students)):
        if not rows:
            continue
        _write_csv(out / f"{label}_fold_results.csv", rows, list(rows[0]))
        for criterion in ("fixed", "selected"):
            items = [
                {
                    "setting": r["setting"],
                    "fold": r["fold"],
                    "tu": r[criterion + "_threshold"],
                    **{metric: r[criterion + "_" + metric] for metric in METRICS},
                }
                for r in rows
            ]
            _write_csv(out / f"{label}_results_{criterion}.csv", items, list(items[0]))
        if full:
            conditions = (
                list(TEACHERS) if label == "teacher" else [f"{STUDENT}|{x}" for x in CONDITIONS]
            )
            comparisons = (
                [
                    ("lstm_6ch", "lstm_9ch"),
                    ("transformer_6ch", "transformer_9ch"),
                    ("lstm_6ch", "transformer_6ch"),
                    ("lstm_9ch", "transformer_9ch"),
                ]
                if label == "teacher"
                else [(f"{STUDENT}|alone", f"{STUDENT}|{name}") for name in TEACHERS]
                + [
                    (f"{STUDENT}|lstm_6ch", f"{STUDENT}|lstm_9ch"),
                    (f"{STUDENT}|transformer_6ch", f"{STUDENT}|transformer_9ch"),
                    (f"{STUDENT}|lstm_6ch", f"{STUDENT}|transformer_6ch"),
                    (f"{STUDENT}|lstm_9ch", f"{STUDENT}|transformer_9ch"),
                ]
            )
            for name, items in zip(
                ("summary", "paired_differences", "comparison_summary"),
                _summary(rows, conditions, comparisons),
            ):
                _write_csv(out / f"{label}_{name}.csv", items, list(items[0]))


def run(config, six_data, nine_data, out, options, reuse):
    """Per fold, train the frozen teachers, then the f8 student alone and distilled."""
    import keras

    jobs = plan(options.folds, bool(reuse) and not options.smoke)
    (out / "completed").mkdir(exist_ok=True)
    progress = Progress(out, jobs, options.smoke, experiment="F")
    training = copy.deepcopy(config["training"])
    if options.smoke:
        training["max_epochs"] = min(training["max_epochs"], options.epochs)
    batch = training["batch_size"]
    six = config["datasets"]["kfall"]["feature_sets"]["six_axis"]
    nine = config["datasets"]["kfall"]["feature_sets"]["nine_channel"]
    teacher_rows, student_rows = [], []
    for fold in options.folds:
        seed = config["reproducibility"]["base_seed"] + fold
        student_stats = six_data.fit_normalization(fold, six)
        stats = {"six_axis": student_stats, "nine_channel": nine_data.fit_normalization(fold, nine)}
        count = options.train_windows if options.smoke else None
        val_count = options.validation_windows if options.smoke else None

        def view(part, profile):
            """Balanced fold view for a part and feature profile; smoke runs cap the size."""
            source = six_data if profile == "six_axis" else nine_data
            selected = count if part == "train" else val_count if part == "validation" else None
            return source.view(
                fold,
                part,
                six if profile == "six_axis" else nine,
                stats[profile],
                count=selected,
                balanced_only=True,
            )

        train, validation = view("train", "six_axis"), view("validation", "six_axis")
        evaluation = validation if options.smoke else view("test", "six_axis")
        caches, teacher_ids, teacher_weights, teacher_models = {}, {}, {}, {}
        for teacher in TEACHERS:
            job = next(
                j
                for j in jobs
                if j["fold"] == fold and j["role"] == "teacher" and j["model"] == teacher
            )
            progress.job(job)
            done = completed(out, job, options.smoke)
            profile = job["features"]
            t_train, t_val = view("train", profile), view("validation", profile)
            t_eval = t_val if options.smoke else view("test", profile)
            if done is None:
                folder = out / f"fold_{fold}" / "teacher" / teacher / uuid.uuid4().hex[:8]
                model = build_model(teacher, config, t_train.shape, seed)
                result = fit(
                    model, t_train, t_val, training, folder, seed=seed, progress=progress.update
                )
                model.trainable = False
                frozen = [w.copy() for w in model.get_weights()]
                row = {
                    "run_id": out.name,
                    "experiment": "F",
                    "role": "teacher",
                    "setting": teacher,
                    "fold": fold,
                    "dataset_id": t_train.dataset_id,
                    "split_id": t_train.split_id,
                    "normalization_id": stats[profile]["normalization_id"],
                    "epochs": result.epochs,
                    "training_seconds": result.training_seconds,
                }
                _evaluate(model, folder, t_val, t_eval, config, row, options.smoke)
                cache = _record_prediction(
                    model, t_train, batch, folder / "train_probability.npz", row["weights_id"]
                )
                if not all(np.array_equal(a, b) for a, b in zip(frozen, model.get_weights())):
                    raise ValueError("F teacher changed while frozen")
                done = _mark(
                    out,
                    job,
                    folder,
                    {"result": row, "teacher_frozen_verified": True, "save_restore_verified": True},
                )
                del model, result, frozen, cache
                keras.backend.clear_session()
            folder = out / done["directory"]
            row = done["result"]
            teacher_rows.append(row)
            teacher_ids[teacher] = file_hash(folder / "model.keras")
            teacher_models[teacher] = keras.models.load_model(folder / "model.keras", compile=False)
            teacher_models[teacher].trainable = False
            teacher_weights[teacher] = [w.copy() for w in teacher_models[teacher].get_weights()]
            caches[teacher] = {}
            for part, filename, target in (
                ("train", "train_probability.npz", t_train),
                ("validation", "validation_predictions.npz", t_val),
            ):
                cache = PredictionCache.load(folder / filename)
                student_target = train if part == "train" else validation
                if (
                    cache.model_id != teacher_ids[teacher]
                    or cache.fold != fold
                    or cache.part != part
                    or cache.normalization_source != stats[profile]
                    or not np.array_equal(cache.window_ids, target.ids)
                    or not np.array_equal(cache.window_ids, student_target.ids)
                    or not np.array_equal(cache.labels, student_target.labels)
                ):
                    raise ValueError("F teacher/student cache alignment differs")
                caches[teacher][part] = cache
            progress.update({"phase": "job_complete"})

        initial_job = next(j for j in jobs if j["fold"] == fold and j["role"] == "initial")
        progress.job(initial_job)
        done = completed(out, initial_job, options.smoke)
        if done is None:
            folder = out / f"fold_{fold}" / "initial" / uuid.uuid4().hex[:8]
            folder.mkdir(parents=True)
            ref = reuse["folds"][str(fold)]["initial"] if reuse and not options.smoke else None
            if ref:
                source, _, _ = checked_source(ref["run"], ref["marker"])
                shutil.copy2(source / "initial.weights.h5", folder / "initial.weights.h5")
            else:
                model = build_model(STUDENT, config, train.shape, seed)
                model.save_weights(folder / "initial.weights.h5")
                del model
                keras.backend.clear_session()
            done = _mark(out, initial_job, folder, {"reuse_source": ref})
        initial = out / done["directory"] / "initial.weights.h5"
        initial_id = file_hash(initial)
        progress.update({"phase": "job_complete"})

        for condition in CONDITIONS:
            job = next(
                j
                for j in jobs
                if j["fold"] == fold and j["role"] == "student" and j["condition"] == condition
            )
            progress.job(job)
            done = completed(out, job, options.smoke)
            if done is None:
                folder = out / f"fold_{fold}" / "student" / condition / uuid.uuid4().hex[:8]
                ref = reuse["folds"][str(fold)]["alone"] if job["action"] == "reuse" else None
                if ref:
                    source, source_record, _ = checked_source(ref["run"], ref["marker"])
                    if source_record["initial_weights_id"] != initial_id:
                        raise ValueError("F reused baseline initial state differs")
                    folder.mkdir(parents=True)
                    for name in ("model.keras", "history.json"):
                        shutil.copy2(source / name, folder / name)
                    model = keras.models.load_model(folder / "model.keras", compile=False)
                    history = read(folder / "history.json")
                    epochs, seconds = history["epochs"], 0.0
                else:
                    model = build_model(STUDENT, config, train.shape, seed)
                    model.load_weights(initial)
                    result = fit(
                        model,
                        train,
                        validation,
                        training,
                        folder,
                        initial_weights=initial,
                        teacher_predictions=caches[condition] if condition != "alone" else None,
                        seed=seed,
                        progress=progress.update,
                    )
                    epochs, seconds = result.epochs, result.training_seconds
                row = {
                    "run_id": out.name,
                    "experiment": "F",
                    "role": "student",
                    "setting": job["setting"],
                    "fold": fold,
                    "dataset_id": train.dataset_id,
                    "split_id": train.split_id,
                    "normalization_id": student_stats["normalization_id"],
                    "epochs": epochs,
                    "training_seconds": seconds,
                    "initial_weights_id": initial_id,
                    "teacher_id": teacher_ids.get(condition),
                    "reused": bool(ref),
                }
                _evaluate(model, folder, validation, evaluation, config, row, options.smoke)
                if condition != "alone" and not all(
                    np.array_equal(a, b)
                    for a, b in zip(
                        teacher_weights[condition], teacher_models[condition].get_weights()
                    )
                ):
                    raise ValueError("F teacher weights changed during student training")
                done = _mark(
                    out,
                    job,
                    folder,
                    {
                        "result": row,
                        "reuse_source": ref,
                        "initial_weights_id": initial_id,
                        "teacher_frozen_verified": True,
                        "save_restore_verified": True,
                    },
                )
                del model
                keras.backend.clear_session()
            student_rows.append(done["result"])
            save_results(out, teacher_rows, student_rows, False)
            progress.update({"phase": "job_complete"})
        del teacher_models, teacher_weights, caches
        keras.backend.clear_session()

    if len(teacher_rows) != 4 * len(options.folds) or len(student_rows) != 5 * len(options.folds):
        raise ValueError("F result count differs")
    save_results(out, teacher_rows, student_rows, not options.smoke)
    report = {
        "status": "passed",
        "experiment": "F",
        "smoke_only": options.smoke,
        "test_data_used": not options.smoke,
        "teacher_results": len(teacher_rows),
        "student_results": len(student_rows),
        "completed_jobs": len(jobs),
        "full_summary_generated": not options.smoke,
    }
    _write_json(out / "run.json", report)
    progress.update({"phase": "complete", "status": "passed"})
    return report
