"""C: one SisFall teacher, fixed KFall folds, paired nested subject subsets."""

import copy
import hashlib
import json
import shutil
import time
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from models import build_model
from models.base import PredictionCache, fit, predict, score_predictions, select_threshold
from preprocessing.kfall import file_hash
from preprocessing.sisfall import FEATURES

from .experiment_0 import _mark, _summarize, _write_csv, _write_json

R2 = Path(__file__).resolve().parents[1]
ROOT = R2.parent


def read(path):
    """Load a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def selections(dataset, fold, seed):
    """Nested seeded subsets (1/2/4/8/all) of a fold's KFall training subjects."""
    subjects = next(s["subjects"]["train"] for s in dataset.splits["folds"] if s["fold"] == fold)
    order = np.random.Generator(np.random.PCG64(seed + fold)).permutation(sorted(subjects)).tolist()
    if len(order) < 8:
        raise ValueError("C requires at least 8 KFall training subjects per fold")
    return {str(n): sorted(order[:n]) for n in [1, 2, 4, 8]} | {"all": sorted(order)}


def make_plan(folds):
    """Jobs: one SisFall teacher, then per fold one initial state and 10 students."""
    return (
        [{"job_id": "sisfall/teacher", "role": "teacher", "fold": 0, "model": "cnn4"}]
        + [
            {"job_id": f"fold{f}/initial", "role": "initial", "fold": f, "model": "tinycnn_f8"}
            for f in folds
        ]
        + [
            {
                "job_id": f"fold{f}/n{n}/{mode}",
                "role": "student",
                "fold": f,
                "model": "tinycnn_f8",
                "count": n,
                "mode": mode,
                "setting": f"tinycnn_f8_n{n}|{mode}",
            }
            for f in folds
            for n in ["1", "2", "4", "8", "all"]
            for mode in ["alone", "distilled"]
        ]
    )


def approve_reuse(config, dataset, enabled=True):
    """Verify a historical full run and collect reusable f8 initial states and alone baselines."""
    if not enabled:
        return {"status": "not_requested", "initial": {}, "alone": {}}
    source = (ROOT / config["c_reuse_source"]).resolve()
    from tests.verify_historical import verify

    verified = verify(source)
    old, identity = read(source / "config.json"), read(source / "identity.json")
    if verified["smoke_only"] or set(identity["folds"]) != set(dataset.folds):
        raise ValueError("C reuse requires a verified full historical run")
    for field in [
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "training",
        "evaluation",
    ]:
        if config[field] != old[field]:
            raise ValueError("C reuse protocol differs: " + field)
    for model in ["cnn4", "tinycnn_f8"]:
        if config["models"][model] != old["models"][model]:
            raise ValueError("C reuse model profile differs")
    for name in ["windows.npy", "window_index.npz", "splits.json", "normalization.json"]:
        if file_hash(dataset.directory / name) != identity["prepared_files"][name]:
            raise ValueError("C reuse data differs: " + name)
    from importlib.metadata import version

    if any(version(name) != value for name, value in identity["versions"].items()):
        raise ValueError("C reuse runtime differs")
    for name in [
        "models/base.py",
        "models/__init__.py",
        "models/cnn4.py",
        "models/cnn8.py",
        "models/tinycnn.py",
    ]:
        if file_hash(R2 / name) != identity["source_code_hashes"][name]:
            raise ValueError("C reuse learning/architecture code differs: " + name)
    result = {
        "status": "passed",
        "source": str(source),
        "verification": verified,
        "initial": {},
        "alone": {},
        "scientific_inputs_byte_equal": True,
    }
    for marker in sorted((source / "completed").glob("*.json")):
        record = read(marker)
        job = record["job"]
        if job["model"] != "tinycnn_f8":
            continue
        category = (
            "initial"
            if job["role"] == "initial"
            else "alone"
            if job["role"] == "student" and job["mode"] == "alone"
            else None
        )
        if category:
            result[category][str(job["fold"])] = {
                "source": str(source),
                "marker": marker.name,
                "sha256": file_hash(marker),
            }
    if any(set(result[k]) != {str(f) for f in dataset.folds} for k in ["initial", "alone"]):
        raise ValueError("C reusable initial/baseline fold set incomplete")
    return result


def checked_reference(reference):
    """Verify a reuse reference's marker and file hashes; return its directory and record."""
    source = Path(reference["source"]).resolve()
    marker = source / "completed" / reference["marker"]
    if not source.is_relative_to(R2 / "results") or file_hash(marker) != reference["sha256"]:
        raise ValueError("Reuse source or marker changed")
    record = read(marker)
    directory = (source / record["directory"]).resolve()
    if not directory.is_relative_to(source):
        raise ValueError("Reuse directory escapes source")
    for name, sha in record["files"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(directory) or file_hash(path) != sha:
            raise ValueError("Reuse source file changed: " + name)
    return directory, record


def completed(out, job):
    """Return the verified completion record of a job, or None if it has not run yet."""
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    if not marker.exists():
        return None
    record = read(marker)
    if record["job"] != job:
        raise ValueError("Completed C job identity differs")
    directory = (out / record["directory"]).resolve()
    if not directory.is_relative_to(out):
        raise ValueError("Completed C directory escapes run")
    for name, sha in record["files"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(directory) or file_hash(path) != sha:
            raise ValueError("Completed C file changed: " + name)
    for name, sha in record.get("teacher_cache_files", {}).items():
        path = (out / name).resolve()
        if not path.is_relative_to(out) or file_hash(path) != sha:
            raise ValueError("Completed C teacher cache changed: " + name)
    required = {
        "initial": {"initial.weights.h5"},
        "teacher": {"model.keras", "history.json", "validation_predictions.npz"},
        "student": {
            "model.keras",
            "history.json",
            "metrics.json",
            "validation_predictions.npz",
            "thresholds.json",
        },
    }[job["role"]]
    if not required <= {Path(name).name for name in record["files"]}:
        raise ValueError("Completed C required files missing")
    return record


class Progress:
    """Live progress tracker for C, written to progress.json."""

    def __init__(self, out, plan, smoke=False, reuse=None):
        self.out, self.plan, self.start, self.last = out, plan, time.perf_counter(), 0
        self.reuse = reuse or {"initial": {}, "alone": {}}
        self.state = {
            "run_id": out.name,
            "status": "running",
            "smoke_only": smoke,
            "planned_jobs": len(plan),
            "planned_students": sum(j["role"] == "student" for j in plan),
            "max_folds": len({j["fold"] for j in plan if j["role"] == "student"}),
        }

    def action(self, job):
        """Return how a job will be executed: reuse, initialize or train."""
        if job["role"] == "initial":
            return "reuse" if str(job["fold"]) in self.reuse["initial"] else "initialize"
        if (
            not self.state["smoke_only"]
            and job["role"] == "student"
            and job["count"] == "all"
            and job["mode"] == "alone"
            and str(job["fold"]) in self.reuse["alone"]
        ):
            return "reuse"
        return "train"

    def job(self, job, **values):
        """Record the start of a job; extra values are merged into the state."""
        self.update(
            {
                "job_id": job["job_id"],
                "phase": "job_start",
                "role": job["role"],
                "setting": job.get(
                    "setting",
                    "SisFall CNN4 선생" if job["role"] == "teacher" else "공통 초기 가중치",
                ),
                "fold": "— (SisFall)" if job["role"] == "teacher" else job["fold"],
                "action": self.action(job),
                "features": FEATURES,
                "epoch": 0,
                "max_epochs": 0,
                "samples": 0,
                "total_samples": 0,
                "loss": None,
                "validation_loss": None,
                **values,
            }
        )

    def update(self, value):
        """Merge values into the state and persist it; training updates are throttled to 5 s."""
        now = time.perf_counter()
        if (
            value.get("phase") == "training"
            and now - self.last < 5
            and value["samples"] != value["total_samples"]
        ):
            return
        self.last = now
        self.state.update(value, elapsed_seconds=now - self.start)
        self.state["updated_at"] = datetime.now(timezone(timedelta(hours=9))).isoformat()
        done = {read(p)["job"]["job_id"] for p in (self.out / "completed").glob("*.json")}
        self.state["completed_jobs"] = len(done)
        self.state["completed_students"] = sum(
            j["role"] == "student" and j["job_id"] in done for j in self.plan
        )
        folds = {j["fold"] for j in self.plan if j["role"] == "student"}
        self.state["completed_folds"] = sum(
            all(j["job_id"] in done for j in self.plan if j["role"] == "student" and j["fold"] == f)
            for f in folds
        )
        self.state["jobs"] = [
            {
                "job_id": j["job_id"],
                "role": j["role"],
                "action": self.action(j),
                "done": j["job_id"] in done,
            }
            for j in self.plan
        ]
        _write_json(self.out / "progress.json", self.state)
        if value.get("phase") != "training":
            print(
                f"[C {self.state['completed_jobs']}/{len(self.plan)}] {self.state.get('job_id', '')} "
                f"{self.state.get('phase')} epoch {self.state.get('epoch', 0)} "
                f"elapsed {self.state['elapsed_seconds'] / 60:.1f} min",
                flush=True,
            )


def _view(dataset, fold, part, stats, subjects=None, count=None):
    """Balanced view over the SisFall feature list."""
    return dataset.view(
        fold, part, FEATURES, stats, subjects=subjects, count=count, balanced_only=True
    )


def _probability(model, view, size, path, model_id):
    """Predict probabilities, tag them with model_id, save and return the cache."""
    cache = predict(model, view, size)
    cache.model_id = model_id
    cache.save(path)
    return cache


def _cache_for(teacher, teacher_id, view, stats, path, size, parent=None):
    """Load or create teacher probabilities for a view, sliced from parent when given."""
    identity = {
        "teacher_id": teacher_id,
        "normalization": stats,
        "ids_sha256": hashlib.sha256(view.ids.tobytes()).hexdigest(),
    }
    if path.exists():
        cache = PredictionCache.load(path)
        if (
            cache.model_id != teacher_id
            or cache.normalization_source != stats
            or not np.array_equal(cache.window_ids, view.ids)
            or not np.array_equal(cache.labels, view.labels)
        ):
            raise ValueError("C teacher cache differs")
        return cache
    if parent is None:
        cache = _probability(teacher, view, size, path, teacher_id)
    else:
        cache = replace(
            parent,
            window_ids=view.ids,
            probabilities=parent.rows(view.ids),
            labels=view.labels,
            trial_ids=view.trial_ids,
            trial_truth=view.trial_truth,
            subset=view.subset,
            part=view.part,
        )
        cache.save(path)
    _write_json(path.with_suffix(".json"), identity)
    return cache


def run(config, kfall, sisfall, out, options, reuse):
    """Train the SisFall teacher once, then per fold the paired students for each subset."""
    import keras

    folds = options.folds
    plan = make_plan(folds)
    (out / "completed").mkdir(exist_ok=True)
    (out / "caches").mkdir(exist_ok=True)
    progress = Progress(out, plan, options.smoke, reuse)
    train_config = copy.deepcopy(config["training"])
    if options.smoke:
        train_config["max_epochs"] = min(options.epochs, train_config["max_epochs"])
    size, seed = train_config["batch_size"], config["reproducibility"]["base_seed"]
    count = options.train_windows if options.smoke else None
    val_count = options.validation_windows if options.smoke else None
    sis_stats = sisfall.fit_normalization(0, FEATURES)
    teacher_job = plan[0]
    progress.job(teacher_job)
    teacher_done = completed(out, teacher_job)
    if teacher_done is None:
        folder = out / "sisfall_teacher" / uuid.uuid4().hex[:8]
        train = _view(sisfall, 0, "train", sis_stats, count=count)
        val = _view(sisfall, 0, "validation", sis_stats, count=val_count)
        teacher = build_model("cnn4", config, train.shape, seed)
        result = fit(teacher, train, val, train_config, folder, seed=seed, progress=progress.update)
        teacher_id = file_hash(result.model_path)
        cache = _probability(teacher, val, size, folder / "validation_predictions.npz", teacher_id)
        restored = keras.models.load_model(result.model_path, compile=False)
        if not np.allclose(
            cache.probabilities, predict(restored, val, size).probabilities, atol=1e-6, rtol=0
        ):
            raise ValueError("SisFall teacher save/restore differs")
        teacher_done = _mark(
            out, teacher_job, folder, {"normalization": sis_stats, "save_restore_verified": True}
        )
        del result, restored, teacher, cache
        keras.backend.clear_session()
    teacher_path = out / teacher_done["directory"] / "model.keras"
    teacher_id = file_hash(teacher_path)
    teacher = keras.models.load_model(teacher_path, compile=False)
    teacher.trainable = False
    teacher_frozen = [w.copy() for w in teacher.get_weights()]
    rows = []
    for fold in folds:
        choices = selections(kfall, fold, seed)
        selection_path = out / f"fold_{fold}_subjects.json"
        if selection_path.exists() and read(selection_path) != choices:
            raise ValueError("C subject selections changed")
        _write_json(selection_path, choices)
        initial_job = next(j for j in plan if j["role"] == "initial" and j["fold"] == fold)
        progress.job(initial_job)
        initial_done = completed(out, initial_job)
        if initial_done is None:
            folder = out / f"fold_{fold}" / "initial" / uuid.uuid4().hex[:8]
            folder.mkdir(parents=True)
            reference = reuse["initial"].get(str(fold))
            if reference:
                source, _ = checked_reference(reference)
                shutil.copy2(source / "initial.weights.h5", folder / "initial.weights.h5")
            else:
                model = build_model("tinycnn_f8", config, (50, 6), seed + fold)
                model.save_weights(folder / "initial.weights.h5")
                del model
            initial_done = _mark(out, initial_job, folder, {"reuse_source": reference})
        initial = out / initial_done["directory"] / "initial.weights.h5"
        initial_id = file_hash(initial)
        full_cache, full_cache_seconds = None, 0.0
        if not options.smoke:
            progress.update(
                {
                    "phase": "teacher_probability_cache",
                    "setting": "SisFall 선생 → KFall 확률",
                    "fold": fold,
                }
            )
            started = time.perf_counter()
            full_teacher_train = _view(kfall, fold, "train", sis_stats, choices["all"])
            full_cache = _cache_for(
                teacher,
                teacher_id,
                full_teacher_train,
                sis_stats,
                out / "caches" / f"fold{fold}_nall_train.npz",
                size,
            )
            full_cache_seconds = time.perf_counter() - started
        for n, subjects in choices.items():
            stats = kfall.fit_normalization(fold, FEATURES, subjects=subjects)
            train = _view(kfall, fold, "train", stats, subjects, count)
            val = _view(kfall, fold, "validation", stats, count=val_count)
            evaluation = val if options.smoke else _view(kfall, fold, "test", stats)
            teacher_train = _view(kfall, fold, "train", sis_stats, subjects, count)
            teacher_val = _view(kfall, fold, "validation", sis_stats, count=val_count)
            cache_start = time.perf_counter()
            train_cache = _cache_for(
                teacher,
                teacher_id,
                teacher_train,
                sis_stats,
                out / "caches" / f"fold{fold}_n{n}_train.npz",
                size,
                parent=full_cache,
            )
            # Validation IDs and teacher normalization are identical across subject conditions.
            val_cache = _cache_for(
                teacher,
                teacher_id,
                teacher_val,
                sis_stats,
                out / "caches" / f"fold{fold}_validation.npz",
                size,
            )
            cache_seconds = (
                time.perf_counter() - cache_start + (full_cache_seconds if n == "1" else 0.0)
            )
            if not np.array_equal(train.ids, train_cache.window_ids) or not np.array_equal(
                val.ids, val_cache.window_ids
            ):
                raise ValueError("C teacher/student raw-window selections differ")
            for mode in ["alone", "distilled"]:
                job = next(
                    j
                    for j in plan
                    if j["role"] == "student"
                    and j["fold"] == fold
                    and j["count"] == n
                    and j["mode"] == mode
                )
                progress.job(job, training_subjects=subjects, train_windows=len(train))
                done = completed(out, job)
                if done is None:
                    folder = out / f"fold_{fold}" / f"n{n}" / mode / uuid.uuid4().hex[:8]
                    reference = (
                        reuse["alone"].get(str(fold))
                        if n == "all" and mode == "alone" and not options.smoke
                        else None
                    )
                    model = build_model("tinycnn_f8", config, train.shape, seed + fold)
                    model.load_weights(initial)
                    initial_weights = [w.copy() for w in model.get_weights()]
                    if reference:
                        source, record = checked_reference(reference)
                        if record["initial_weights_id"] != initial_id:
                            raise ValueError("Reusable baseline initial weights differ")
                        folder.mkdir(parents=True)
                        for name in ["model.keras", "history.json", "best.weights.h5"]:
                            shutil.copy2(source / name, folder / name)
                        model = keras.models.load_model(folder / "model.keras", compile=False)
                        history = read(folder / "history.json")
                        training_seconds, epochs = 0.0, history["epochs"]
                        historical_seconds = history["seconds"]
                    else:
                        result = fit(
                            model,
                            train,
                            val,
                            train_config,
                            folder,
                            initial_weights=initial,
                            teacher_predictions={"train": train_cache, "validation": val_cache}
                            if mode == "distilled"
                            else None,
                            seed=seed + fold,
                            progress=progress.update,
                        )
                        training_seconds, epochs, historical_seconds = (
                            result.training_seconds,
                            result.epochs,
                            0.0,
                        )
                    sha = file_hash(folder / "model.keras")
                    vc = _probability(model, val, size, folder / "validation_predictions.npz", sha)
                    decision = select_threshold(vc, config["evaluation"])
                    prediction = _probability(
                        model,
                        evaluation,
                        size,
                        folder
                        / (
                            "validation_check_predictions.npz"
                            if options.smoke
                            else "test_predictions.npz"
                        ),
                        sha,
                    )
                    restored = keras.models.load_model(folder / "model.keras", compile=False)
                    if not np.allclose(
                        prediction.probabilities,
                        predict(restored, evaluation, size).probabilities,
                        atol=1e-6,
                        rtol=0,
                    ):
                        raise ValueError("C student save/restore differs")
                    thresholds = {
                        "fixed": config["evaluation"]["fixed_threshold"],
                        "selected": decision.threshold,
                    }
                    scores = score_predictions(
                        prediction, thresholds, config["classes"]["positive"]
                    )
                    row = {
                        "run_id": out.name,
                        "experiment": "C",
                        "setting": job["setting"],
                        "fold": fold,
                        "dataset_id": kfall.summary["data_content_id"],
                        "split_id": kfall.summary["split_id"],
                        "normalization_id": stats["normalization_id"],
                        "weights_id": sha,
                        "parameters": model.count_params(),
                        "epochs": epochs,
                        "training_seconds": training_seconds,
                        "historical_training_seconds": historical_seconds,
                        "reused": bool(reference),
                        "subject_condition": n,
                        "training_subjects": subjects,
                    }
                    for criterion, values in scores.items():
                        row.update({criterion + "_" + key: value for key, value in values.items()})
                    _write_json(
                        folder / "thresholds.json",
                        {
                            "source": "validation",
                            "selected": decision.threshold,
                            "candidates": decision.candidates,
                        },
                    )
                    _write_json(folder / "normalization.json", stats)
                    _write_json(folder / "metrics.json", row)
                    probe = build_model("tinycnn_f8", config, train.shape, seed + fold)
                    probe.load_weights(initial)
                    if not all(
                        np.array_equal(a, b) for a, b in zip(initial_weights, probe.get_weights())
                    ):
                        raise ValueError("C paired initial state differs")
                    if (
                        not all(
                            np.array_equal(a, b)
                            for a, b in zip(teacher_frozen, teacher.get_weights())
                        )
                        or file_hash(teacher_path) != teacher_id
                    ):
                        raise ValueError("C teacher weights changed")
                    done = _mark(
                        out,
                        job,
                        folder,
                        {
                            "result": row,
                            "initial_weights_id": initial_id,
                            "normalization": stats,
                            "reuse_source": reference,
                            "shared_initialization_verified": True,
                            "teacher_frozen_verified": True,
                            "save_restore_verified": True,
                            "teacher_id": teacher_id,
                            "cache_seconds": cache_seconds if mode == "distilled" else 0.0,
                            "teacher_cache_files": {
                                p.relative_to(out).as_posix(): file_hash(p)
                                for p in [
                                    out / "caches" / f"fold{fold}_n{n}_train.npz",
                                    out / "caches" / f"fold{fold}_validation.npz",
                                ]
                            }
                            if mode == "distilled"
                            else {},
                        },
                    )
                    del model, restored, probe, prediction, vc, initial_weights
                    keras.backend.clear_session()
                rows.append(done["result"])
                save_results(
                    out, rows, folds if not options.smoke and len(rows) == 10 * len(folds) else None
                )
                progress.update({"phase": "job_complete"})
            del train_cache, val_cache
    if len(rows) != 10 * len(folds):
        raise ValueError("C student result set incomplete")
    report = {
        "status": "passed",
        "experiment": "C",
        "smoke_only": options.smoke,
        "test_data_used": not options.smoke,
        "result_rows": len(rows),
        "completed_jobs": len(plan),
        "full_summary_generated": not options.smoke,
        "reused_students": sum(r["reused"] for r in rows),
        "new_student_trainings": sum(not r["reused"] for r in rows),
        "results": rows,
    }
    _write_json(out / "run.json", report)
    progress.update({"phase": "complete", "status": "passed"})
    return report


def save_results(out, rows, folds):
    """Write fold CSVs; with folds, also per-subject-condition summaries and timing."""
    _write_csv(out / "fold_results.csv", rows, list(rows[0]))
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
    for criterion in ["fixed", "selected"]:
        items = [
            {
                "setting": r["setting"],
                "fold": r["fold"],
                "tu": r[criterion + "_threshold"],
                **{m: r[criterion + "_" + m] for m in fields[2:-1]},
            }
            for r in rows
        ]
        _write_csv(out / f"results_{criterion}.csv", items, fields)
    if folds is not None:
        combined = [[], [], []]
        for n in ["1", "2", "4", "8", "all"]:
            result = _summarize([r for r in rows if r["subject_condition"] == n], folds)
            for destination, values in zip(combined, result):
                destination.extend(dict(subject_condition=n, **v) for v in values)
        for name, values in zip(["summary", "paired_differences", "comparison_summary"], combined):
            _write_csv(out / f"{name}.csv", values, list(values[0]))
        timing = []
        for marker in sorted((out / "completed").glob("*.json")):
            record = read(marker)
            if record["job"]["role"] == "initial":
                continue
            history = read(out / record["directory"] / "history.json")
            reused = bool(record.get("reuse_source"))
            timing.append(
                {
                    "job_id": record["job"]["job_id"],
                    "role": record["job"]["role"],
                    "reused": reused,
                    "training_seconds_new": 0.0 if reused else history["seconds"],
                    "historical_training_seconds": history["seconds"] if reused else 0.0,
                    "cache_seconds": record.get("cache_seconds", 0.0),
                }
            )
        _write_csv(out / "timing.csv", timing, list(timing[0]))
