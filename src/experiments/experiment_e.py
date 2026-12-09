"""E orchestration: SisFall teachers, paired KFall six-axis students."""

import copy
import hashlib
import json
import shutil
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from models import build_model
from models.base import PredictionCache, fit, predict, score_predictions, select_threshold
from preprocessing.kfall import file_hash

from .experiment_0 import _mark, _restore_check, _write_csv, _write_json

R2 = Path(__file__).resolve().parents[1]
STUDENTS = ("tinycnn_f8", "tinycnn_f4", "tinycnn_f2")
TEACHERS = ("cnn4_6ch", "cnn4_9ch")
CONDITIONS = ("alone", *TEACHERS)
METRICS = ("trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec")


def read(path):
    """Load a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_config(config):
    """Require D's protocol, C's SisFall/teacher settings and the fixed E definition."""
    d = read(R2 / "configs/experiment_d.json")
    c = read(R2 / "configs/experiment_c.json")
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
        if config[key] != d[key]:
            raise ValueError("E must retain D protocol: " + key)
    if config["sisfall"] != c["sisfall"] or c["models"]["cnn4"] != config["models"]["cnn4_6ch"]:
        raise ValueError("E must retain C SisFall/6-channel teacher protocol")
    if config["student_prepared_dir"] != c["prepared_dir"]:
        raise ValueError("E students require C KFall six-axis prepared data")
    expected = {
        "teachers": list(TEACHERS),
        "students": list(STUDENTS),
        "student_features": "six_axis",
        "teacher_datasets": {"cnn4_6ch": "sisfall", "cnn4_9ch": "sisfall_e_nine"},
        "teacher_inference_features": {"cnn4_6ch": "six_axis", "cnn4_9ch": "nine_channel"},
        "conditions": list(CONDITIONS),
    }
    if (
        config["experiments"] != {"enabled": ["E"], "definitions": {"E": expected}}
        or config["reuse_policy"] != "verified_C_teacher_and_f8_KD6_D_initial_and_alone"
        or config["paths"]["output_root"] != "src/results/experiment_e"
    ):
        raise ValueError("Unsupported E condition or output definition")


def plan(folds, reuse=False):
    """List SisFall teacher jobs, then per fold the initial and per-condition student jobs."""
    if not folds or len(folds) != len(set(folds)) or not set(folds) <= set(range(5)):
        raise ValueError("E requires unique KFall folds")
    jobs = [
        {
            "job_id": f"sisfall/teacher/{t}",
            "role": "teacher",
            "fold": None,
            "model": t,
            "setting": t,
            "features": "six_axis" if t == TEACHERS[0] else "nine_channel",
            "action": "reuse" if reuse and t == TEACHERS[0] else "train",
        }
        for t in TEACHERS
    ]
    for fold in folds:
        for student in STUDENTS:
            jobs.append(
                {
                    "job_id": f"fold{fold}/initial/{student}",
                    "role": "initial",
                    "fold": fold,
                    "model": student,
                    "setting": student,
                    "features": "six_axis",
                    "action": "reuse" if reuse else "initialize",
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
                        "action": (
                            "reuse"
                            if reuse
                            and (
                                condition == "alone"
                                or student == "tinycnn_f8"
                                and condition == "cnn4_6ch"
                            )
                            else "train"
                        ),
                    }
                )
    return jobs


def completed(out, job, smoke):
    """Return a job's completion record after verifying its files, or None if not done."""
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    if not marker.exists():
        return None
    record = read(marker)
    if record["job"] != job:
        raise ValueError("E completed job changed")
    folder = (out / record["directory"]).resolve()
    if not folder.is_relative_to(out.resolve()):
        raise ValueError("E completed folder outside run")
    required = (
        {"initial.weights.h5"}
        if job["role"] == "initial"
        else {"model.keras", "history.json", "validation_predictions.npz"}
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
    if not required <= {Path(p).name for p in record["files"]}:
        raise ValueError("E completed files missing")
    for relative, sha in record["files"].items():
        path = (out / relative).resolve()
        if not path.is_relative_to(folder) or file_hash(path) != sha:
            raise ValueError("E completed file changed: " + relative)
    return record


def checked_source(run, marker_name):
    """Load a completion marker from a passed earlier run and verify its file hashes."""
    run = Path(run).resolve()
    if (
        not run.is_relative_to((R2 / "results").resolve())
        or read(run / "run.json")["status"] != "passed"
    ):
        raise ValueError("E source run is unverified")
    marker = run / "completed" / marker_name
    record = read(marker)
    folder = (run / record["directory"]).resolve()
    if not folder.is_relative_to(run):
        raise ValueError("E reuse source outside run")
    for relative, sha in record["files"].items():
        path = (run / relative).resolve()
        if not path.is_relative_to(folder) or file_hash(path) != sha:
            raise ValueError("E reuse source file changed: " + relative)
    return (
        folder,
        record,
        {"run": str(run), "marker": marker_name, "marker_sha256": file_hash(marker)},
    )


def review_reuse(config, kfall, kfall9, sisfall):
    """Verify full C/D runs and data identities; return C/D artifacts that E may reuse."""
    sources = {key: (R2.parent / value).resolve() for key, value in config["reuse_sources"].items()}
    c, d = sources["C"], sources["D"]
    if c.parent != R2 / "results/experiment_c" or d.parent != R2 / "results/experiment_d":
        raise ValueError("E reuse run folder differs")
    for run, letter in ((c, "C"), (d, "D")):
        report = read(run / "run.json")
        if report["status"] != "passed" or report["smoke_only"] or report["experiment"] != letter:
            raise ValueError("E reuse requires passed full " + letter)
        old = read(run / "config.json")
        for key in ("training", "evaluation", "classes", "reproducibility", "preprocessing"):
            if old[key] != config[key]:
                raise ValueError("E reuse protocol differs: " + letter + "/" + key)
    if (
        file_hash(sisfall.directory / "summary.json")
        != read(c / "identity.json")["sisfall_summary_sha256"]
    ):
        raise ValueError("E C teacher prepared data differs")
    if (
        file_hash(kfall.directory / "summary.json")
        != read(c / "identity.json")["kfall_summary_sha256"]
    ):
        raise ValueError("E C KFall student prepared data differs")
    d_identity = read(d / "identity.json")
    for name, sha in d_identity["prepared_files"].items():
        if file_hash(kfall9.directory / name) != sha:
            raise ValueError("E D KFall prepared file differs: " + name)
    if (
        kfall.summary["data_content_id"] != kfall9.summary["data_content_id"]
        or kfall.summary["split_id"] != kfall9.summary["split_id"]
        or not np.array_equal(kfall.index["window_id"], kfall9.index["window_id"])
        or not np.array_equal(kfall.index["label"], kfall9.index["label"])
    ):
        raise ValueError("E KFall six/nine identities differ")
    for start in range(0, len(kfall.windows), 4096):
        stop = min(start + 4096, len(kfall.windows))
        if not np.array_equal(kfall.windows[start:stop], kfall9.windows[start:stop, :, :6]):
            raise ValueError("E KFall six/nine sensor values differ")
    _, teacher, teacher_ref = checked_source(c, "sisfall__teacher.json")
    if teacher["job"]["model"] != "cnn4" or teacher["normalization"] != sisfall.fit_normalization(
        0, sisfall.features
    ):
        raise ValueError("E C teacher normalization/model differs")
    review = {"teacher6": teacher_ref, "folds": {}}
    for fold in range(5):
        stats = kfall.fit_normalization(
            fold, config["datasets"]["kfall"]["feature_sets"]["six_axis"]
        )
        entries = {}
        for student in STUDENTS:
            _, initial, initial_ref = checked_source(d, f"fold{fold}__initial__{student}.json")
            _, alone, alone_ref = checked_source(d, f"fold{fold}__student__{student}__alone.json")
            row = alone["result"]
            if (
                row["dataset_id"] != kfall.summary["data_content_id"]
                or row["split_id"] != kfall.summary["split_id"]
                or row["normalization_id"] != stats["normalization_id"]
                or alone["initial_weights_id"] != initial["files"][next(iter(initial["files"]))]
            ):
                raise ValueError("E D student baseline differs")
            entries[student] = {"initial": initial_ref, "alone": alone_ref}
        _, kd6, kd6_ref = checked_source(c, f"fold{fold}__nall__distilled.json")
        row = kd6["result"]
        if (
            row["dataset_id"] != kfall.summary["data_content_id"]
            or row["split_id"] != kfall.summary["split_id"]
            or row["normalization_id"] != stats["normalization_id"]
            or kd6["initial_weights_id"]
            != checked_source(d, f"fold{fold}__initial__tinycnn_f8.json")[1]["files"][
                next(iter(checked_source(d, f"fold{fold}__initial__tinycnn_f8.json")[1]["files"]))
            ]
            or kd6["teacher_id"]
            != teacher["files"][next(k for k in teacher["files"] if k.endswith("/model.keras"))]
        ):
            raise ValueError("E C f8 KD6 identity differs")
        entries["tinycnn_f8"]["cnn4_6ch"] = kd6_ref
        review["folds"][str(fold)] = entries
    return review


def mapped_teacher_stats(stats, kfall_features):
    """Relabel SisFall nine-channel teacher statistics with KFall channel names."""
    mapped = copy.deepcopy(stats)
    if (
        len(mapped["features"]) != 9
        or len(kfall_features) != 9
        or mapped["features"][:6] != kfall_features[:6]
    ):
        raise ValueError("E nine-channel positional mapping differs")
    mapped["source_features"] = mapped["features"]
    mapped["features"] = list(kfall_features)
    mapped["mapping"] = "position_7_to_9_MMA8451Q_g_to_KFall_orientation_dimensionless"
    mapped["normalization_id"] = hashlib.sha256(
        json.dumps(mapped, sort_keys=True).encode()
    ).hexdigest()
    return mapped


class Progress:
    """Track job progress in progress.json and print each non-training update."""

    def __init__(self, out, jobs, smoke, experiment="E"):
        self.out, self.jobs, self.start = out, jobs, time.perf_counter()
        self.experiment = experiment
        self.last = 0
        self.state = {
            "run_id": out.name,
            "status": "running",
            "smoke_only": smoke,
            "planned_jobs": len(jobs),
            "planned_students": sum(j["role"] == "student" for j in jobs),
            "max_folds": len({j["fold"] for j in jobs if j["role"] == "student"}),
        }
        self.update(
            {"phase": "starting", "job_id": "", "fold": "—", "setting": "—", "features": "—"}
        )

    def job(self, job):
        """Reset the displayed state at the start of a job."""
        self.update(
            {
                "job_id": job["job_id"],
                "fold": job["fold"] if job["fold"] is not None else "SisFall",
                "setting": job["setting"],
                "features": job["features"],
                "phase": "job_start",
                "epoch": 0,
                "max_epochs": 0,
                "samples": 0,
                "total_samples": 0,
                "loss": None,
                "validation_loss": None,
            }
        )

    def update(self, values):
        """Merge values (training updates throttled to 5 s), recount done jobs, save progress."""
        now = time.perf_counter()
        if (
            values.get("phase") == "training"
            and now - self.last < 5
            and values.get("samples") != values.get("total_samples")
        ):
            return
        self.last = now
        self.state.update(values, elapsed_seconds=now - self.start)
        self.state["updated_at"] = datetime.now(timezone(timedelta(hours=9))).isoformat()
        done = {read(p)["job"]["job_id"] for p in (self.out / "completed").glob("*.json")}
        self.state["completed_jobs"] = len(done)
        self.state["completed_students"] = sum(
            j["role"] == "student" and j["job_id"] in done for j in self.jobs
        )
        self.state["completed_folds"] = sum(
            all(
                j["job_id"] in done
                for j in self.jobs
                if j["role"] == "student" and j["fold"] == fold
            )
            for fold in {j["fold"] for j in self.jobs if j["role"] == "student"}
        )
        self.state["jobs"] = [
            {"job_id": j["job_id"], "action": j["action"], "done": j["job_id"] in done}
            for j in self.jobs
        ]
        _write_json(self.out / "progress.json", self.state)
        if values.get("phase") != "training":
            print(
                f"[{self.experiment} {len(done)}/{len(self.jobs)} | students {self.state['completed_students']}/{self.state['planned_students']}] "
                f"{self.state.get('job_id')} {self.state.get('phase')}",
                flush=True,
            )


def _probability(model, view, batch, path, model_id):
    cache = predict(model, view, batch)
    cache.model_id = model_id
    cache.save(path)
    return cache


def _teacher_cache(teacher, teacher_id, view, path, batch):
    """Load a teacher probability cache after checking its identity, else create it."""
    if path.exists():
        cache = PredictionCache.load(path)
        if (
            cache.model_id != teacher_id
            or cache.normalization_source != view.normalization_source
            or cache.dataset_id != view.dataset_id
            or cache.split_id != view.split_id
            or cache.fold != view.fold
            or cache.part != view.part
            or not np.array_equal(cache.window_ids, view.ids)
            or not np.array_equal(cache.labels, view.labels)
        ):
            raise ValueError("E teacher probability cache identity differs")
        return cache
    return _probability(teacher, view, batch, path, teacher_id)


def _copy_artifacts(folder, target, names):
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(folder / name, target / name)


def run(config, kfall, kfall9, sisfall6, sisfall9, out, options, reuse):
    """Train or reuse SisFall teachers, then each fold's students; return the run report."""
    import keras

    jobs = plan(options.folds, bool(reuse) and not options.smoke)
    (out / "completed").mkdir(exist_ok=True)
    (out / "caches").mkdir(exist_ok=True)
    progress = Progress(out, jobs, options.smoke)
    training = copy.deepcopy(config["training"])
    if options.smoke:
        training["max_epochs"] = min(options.epochs, training["max_epochs"])
    batch = training["batch_size"]
    seed = config["reproducibility"]["base_seed"]
    count = options.train_windows if options.smoke else None
    val_count = options.validation_windows if options.smoke else None
    six = config["datasets"]["kfall"]["feature_sets"]["six_axis"]
    nine = config["datasets"]["kfall"]["feature_sets"]["nine_channel"]
    datasets = {"cnn4_6ch": sisfall6, "cnn4_9ch": sisfall9}
    stats = {t: datasets[t].fit_normalization(0, datasets[t].features) for t in TEACHERS}
    teacher_models, teacher_ids = {}, {}
    for job in jobs[:2]:
        progress.job(job)
        t = job["model"]
        done = completed(out, job, options.smoke)
        if done is None:
            folder = out / "sisfall_teacher" / t / uuid.uuid4().hex[:8]
            source_ref = reuse["teacher6"] if job["action"] == "reuse" else None
            if source_ref:
                source, _, _ = checked_source(source_ref["run"], source_ref["marker"])
                _copy_artifacts(source, folder, ("model.keras", "history.json"))
                model = keras.models.load_model(folder / "model.keras", compile=False)
            else:
                train = datasets[t].view(
                    0, "train", datasets[t].features, stats[t], count=count, balanced_only=True
                )
                val = datasets[t].view(
                    0,
                    "validation",
                    datasets[t].features,
                    stats[t],
                    count=val_count,
                    balanced_only=True,
                )
                model = build_model(t, config, train.shape, seed)
                fit(model, train, val, training, folder, seed=seed, progress=progress.update)
            val = datasets[t].view(
                0, "validation", datasets[t].features, stats[t], count=val_count, balanced_only=True
            )
            model_id = file_hash(folder / "model.keras")
            cache = _probability(model, val, batch, folder / "validation_predictions.npz", model_id)
            restored = keras.models.load_model(folder / "model.keras", compile=False)
            if not np.allclose(
                cache.probabilities, predict(restored, val, batch).probabilities, atol=1e-6, rtol=0
            ):
                raise ValueError("E teacher save/restore differs")
            done = _mark(
                out,
                job,
                folder,
                {
                    "normalization": stats[t],
                    "reuse_source": source_ref,
                    "save_restore_verified": True,
                },
            )
            del model, restored, cache
            keras.backend.clear_session()
        path = out / done["directory"] / "model.keras"
        teacher_ids[t] = file_hash(path)
        teacher_models[t] = keras.models.load_model(path, compile=False)
        teacher_models[t].trainable = False
        progress.update({"phase": "job_complete"})
    teacher_weights = {t: [w.copy() for w in teacher_models[t].get_weights()] for t in TEACHERS}
    rows = []
    for fold in options.folds:
        student_stats = kfall.fit_normalization(fold, six)
        teacher_stats = {
            "cnn4_6ch": stats["cnn4_6ch"],
            "cnn4_9ch": mapped_teacher_stats(stats["cnn4_9ch"], nine),
        }
        student_train = kfall.view(
            fold, "train", six, student_stats, count=count, balanced_only=True
        )
        student_val = kfall.view(
            fold, "validation", six, student_stats, count=val_count, balanced_only=True
        )
        evaluation = student_val if options.smoke else kfall.view(fold, "test", six, student_stats)
        caches = {}
        for t in TEACHERS:
            feature_set = six if t == "cnn4_6ch" else nine
            progress.update(
                {
                    "phase": "teacher_probability_cache",
                    "fold": fold,
                    "setting": t + " → KFall windows",
                    "features": feature_set,
                }
            )
            caches[t] = {}
            for part, selected in (("train", count), ("validation", val_count)):
                source_dataset = kfall if t == "cnn4_6ch" else kfall9
                view = source_dataset.view(
                    fold, part, feature_set, teacher_stats[t], count=selected, balanced_only=True
                )
                path = out / "caches" / f"fold{fold}_{t}_{part}.npz"
                caches[t][part] = _teacher_cache(
                    teacher_models[t], teacher_ids[t], view, path, batch
                )
                target = student_train if part == "train" else student_val
                if not np.array_equal(caches[t][part].window_ids, target.ids):
                    raise ValueError("E teacher/student window IDs differ")
        for student in STUDENTS:
            initial_job = next(
                j
                for j in jobs
                if j["role"] == "initial" and j["fold"] == fold and j["model"] == student
            )
            progress.job(initial_job)
            initial_done = completed(out, initial_job, options.smoke)
            if initial_done is None:
                folder = out / f"fold_{fold}" / student / "initial" / uuid.uuid4().hex[:8]
                folder.mkdir(parents=True)
                source_ref = (
                    reuse["folds"][str(fold)][student]["initial"]
                    if reuse and not options.smoke
                    else None
                )
                if source_ref:
                    source, _, _ = checked_source(source_ref["run"], source_ref["marker"])
                    shutil.copy2(source / "initial.weights.h5", folder / "initial.weights.h5")
                else:
                    model = build_model(student, config, student_train.shape, seed + fold)
                    model.save_weights(folder / "initial.weights.h5")
                    del model
                    keras.backend.clear_session()
                initial_done = _mark(out, initial_job, folder, {"reuse_source": source_ref})
            initial = out / initial_done["directory"] / "initial.weights.h5"
            initial_id = file_hash(initial)
            progress.update({"phase": "job_complete"})
            for condition in CONDITIONS:
                job = next(
                    j
                    for j in jobs
                    if j["role"] == "student"
                    and j["fold"] == fold
                    and j["model"] == student
                    and j["condition"] == condition
                )
                progress.job(job)
                done = completed(out, job, options.smoke)
                if done is None:
                    folder = out / f"fold_{fold}" / student / condition / uuid.uuid4().hex[:8]
                    source_ref = (
                        reuse["folds"][str(fold)][student].get(condition)
                        if reuse and not options.smoke and job["action"] == "reuse"
                        else None
                    )
                    if source_ref:
                        source, source_record, _ = checked_source(
                            source_ref["run"], source_ref["marker"]
                        )
                        if source_record["initial_weights_id"] != initial_id:
                            raise ValueError("E reused student initial state differs")
                        _copy_artifacts(source, folder, ("model.keras", "history.json"))
                        model = keras.models.load_model(folder / "model.keras", compile=False)
                        history = read(folder / "history.json")
                        epochs, seconds = history["epochs"], 0.0
                        historical_seconds = history["seconds"]
                    else:
                        model = build_model(student, config, student_train.shape, seed + fold)
                        model.load_weights(initial)
                        result = fit(
                            model,
                            student_train,
                            student_val,
                            training,
                            folder,
                            initial_weights=initial,
                            teacher_predictions=caches[condition] if condition != "alone" else None,
                            seed=seed + fold,
                            progress=progress.update,
                        )
                        epochs, seconds, historical_seconds = (
                            result.epochs,
                            result.training_seconds,
                            0.0,
                        )
                    model_id = file_hash(folder / "model.keras")
                    val = _probability(
                        model, student_val, batch, folder / "validation_predictions.npz", model_id
                    )
                    decision = select_threshold(val, config["evaluation"])
                    scored = _probability(
                        model,
                        evaluation,
                        batch,
                        folder
                        / (
                            "validation_check_predictions.npz"
                            if options.smoke
                            else "test_predictions.npz"
                        ),
                        model_id,
                    )
                    _restore_check(model, folder / "model.keras", evaluation, batch)
                    scores = score_predictions(
                        scored,
                        {
                            "fixed": config["evaluation"]["fixed_threshold"],
                            "selected": decision.threshold,
                        },
                        config["classes"]["positive"],
                    )
                    row = {
                        "run_id": out.name,
                        "experiment": "E",
                        "setting": job["setting"],
                        "fold": fold,
                        "dataset_id": kfall.summary["data_content_id"],
                        "split_id": kfall.summary["split_id"],
                        "normalization_id": student_stats["normalization_id"],
                        "weights_id": model_id,
                        "parameters": model.count_params(),
                        "epochs": epochs,
                        "training_seconds": seconds,
                        "historical_training_seconds": historical_seconds,
                        "reused": bool(source_ref),
                        "initial_weights_id": initial_id,
                        "teacher_id": teacher_ids.get(condition),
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
                    _write_json(folder / "metrics.json", row)
                    _write_json(folder / "normalization.json", student_stats)
                    if condition != "alone":
                        for part in ("train", "validation"):
                            if caches[condition][part].model_id != teacher_ids[condition]:
                                raise ValueError("E teacher cache model differs")
                        if not all(
                            np.array_equal(a, b)
                            for a, b in zip(
                                teacher_weights[condition], teacher_models[condition].get_weights()
                            )
                        ):
                            raise ValueError("E teacher weights changed")
                    done = _mark(
                        out,
                        job,
                        folder,
                        {
                            "result": row,
                            "reuse_source": source_ref,
                            "initial_weights_id": initial_id,
                            "teacher_id": teacher_ids.get(condition),
                            "teacher_cache_files": {
                                part: file_hash(
                                    out / "caches" / f"fold{fold}_{condition}_{part}.npz"
                                )
                                for part in ("train", "validation")
                            }
                            if condition != "alone"
                            else {},
                            "shared_initialization_verified": True,
                            "teacher_frozen_verified": True,
                            "save_restore_verified": True,
                        },
                    )
                    del model, val, scored
                    keras.backend.clear_session()
                rows.append(done["result"])
                save_results(
                    out, rows, options.folds if not options.smoke and len(rows) == 45 else None
                )
                progress.update({"phase": "job_complete"})
    if len(rows) != 9 * len(options.folds):
        raise ValueError("E student result count differs")
    report = {
        "status": "passed",
        "experiment": "E",
        "smoke_only": options.smoke,
        "test_data_used": not options.smoke,
        "result_rows": len(rows),
        "completed_jobs": len(jobs),
        "full_summary_generated": not options.smoke,
        "reused_students": sum(bool(r["reused"]) for r in rows),
        "new_student_trainings": sum(not r["reused"] for r in rows),
    }
    _write_json(out / "run.json", report)
    progress.update({"phase": "complete", "status": "passed"})
    return report


def save_results(out, rows, folds):
    """Write per-fold CSVs; when folds are given, also five-fold summaries and deltas."""
    _write_csv(out / "fold_results.csv", rows, list(rows[0]))
    for criterion in ("fixed", "selected"):
        result = [
            {
                "setting": r["setting"],
                "fold": r["fold"],
                "tu": r[criterion + "_threshold"],
                **{metric: r[criterion + "_" + metric] for metric in METRICS},
            }
            for r in rows
        ]
        _write_csv(out / f"results_{criterion}.csv", result, list(result[0]))
    if folds is None:
        return
    if set(folds) != set(range(5)):
        raise ValueError("E full summary needs five folds")
    lookup = {(r["fold"], r["setting"]): r for r in rows}
    if len(lookup) != 45:
        raise ValueError("E full summary needs 45 distinct results")
    summaries, paired, comparisons = [], [], []
    for student in STUDENTS:
        for condition in CONDITIONS:
            setting = f"{student}|{condition}"
            for criterion in ("fixed", "selected"):
                for metric in METRICS:
                    values = [lookup[fold, setting][criterion + "_" + metric] for fold in range(5)]
                    summaries.append(
                        {
                            "setting": setting,
                            "criterion": criterion,
                            "metric": metric,
                            "mean": float(np.mean(values)),
                            "sd": float(np.std(values, ddof=1)),
                            "folds": 5,
                        }
                    )
        for left, right in (("alone", "cnn4_6ch"), ("alone", "cnn4_9ch"), ("cnn4_6ch", "cnn4_9ch")):
            for criterion in ("fixed", "selected"):
                for metric in METRICS:
                    deltas = []
                    for fold in range(5):
                        delta = (
                            lookup[fold, f"{student}|{right}"][criterion + "_" + metric]
                            - lookup[fold, f"{student}|{left}"][criterion + "_" + metric]
                        )
                        deltas.append(delta)
                        paired.append(
                            {
                                "student": student,
                                "comparison": right + "-" + left,
                                "criterion": criterion,
                                "metric": metric,
                                "fold": fold,
                                "delta": delta,
                            }
                        )
                    comparisons.append(
                        {
                            "student": student,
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
    for name, data in (
        ("summary", summaries),
        ("paired_differences", paired),
        ("comparison_summary", comparisons),
    ):
        _write_csv(out / f"{name}.csv", data, list(data[0]))
