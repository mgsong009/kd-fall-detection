"""R2 A: explicit shared teachers/initial states, verified reuse and live progress."""

import copy
import json
import shutil
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from models import build_model
from models.base import PredictionCache, fit, predict, score_predictions, select_threshold
from preprocessing.kfall import file_hash

from .experiment_0 import _mark, _restore_check, _write_csv, _write_json

R2 = Path(__file__).resolve().parents[1]
METRICS = ["trial_sens", "trial_spec", "trial_gmean", "win_sens", "win_spec"]


def validate_config(config):
    """Check that A keeps Experiment 0's protocol and the fixed teacher/student grid."""
    d = config["experiments"]["definitions"]["A"]
    students = ["tinycnn_f8", "tinycnn_f4", "tinycnn_f2", "tinycnn_f1"]
    if (
        d["teachers"] != ["cnn4", "cnn8"]
        or d["students"] != students
        or d["features"] != "six_axis"
    ):
        raise ValueError("A requires two teachers and four fixed student sizes on six axes")
    expected = [
        {
            "setting": s + "|" + (t or "alone"),
            "student": s,
            "mode": "distilled" if t else "alone",
            "teacher": t,
        }
        for s in students
        for t in [None, "cnn4", "cnn8"]
    ]
    if d["conditions"] != expected:
        raise ValueError("A conditions differ or contain missing/duplicate settings")
    baseline = json.loads((R2 / "configs/experiment_0.json").read_text(encoding="utf-8"))
    for key in [
        "runtime",
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "training",
        "evaluation",
    ]:
        if config[key] != baseline[key]:
            raise ValueError("A must preserve experiment 0 protocol: " + key)
    for name in ["cnn4", "tinycnn_f8"]:
        if config["models"][name] != baseline["models"][name]:
            raise ValueError("Baseline model profile changed: " + name)
    for f, n in [(4, 178), (2, 66), (1, 28)]:
        profile = {**baseline["models"]["tinycnn_f8"], "filters": f, "audit_parameters": n}
        if config["models"]["tinycnn_f" + str(f)] != profile:
            raise ValueError("Student profile differs")
    if config["models"]["cnn8"] != {
        **baseline["models"]["cnn4"],
        "filters": 64,
        "depth": 8,
        "audit_parameters": 89858,
    }:
        raise ValueError("CNN8 profile differs")


def make_plan(config, fold_ids, approved_reuse=None):
    """Build per-fold jobs (2 teachers, 4 initial states, 12 students); mark approved reuse."""
    validate_config(config)
    if (
        not fold_ids
        or len(set(fold_ids)) != len(fold_ids)
        or any(type(f) is not int or f not in range(5) for f in fold_ids)
    ):
        raise ValueError("Unique valid folds required")
    jobs = []
    definition = config["experiments"]["definitions"]["A"]
    for fold in fold_ids:

        def add(role, model, suffix, **extra):
            """Append one job record for the current fold."""
            key = f"fold{fold}/{suffix}"
            jobs.append(
                {
                    "job_id": key,
                    "experiment": "A",
                    "fold": fold,
                    "role": role,
                    "model": model,
                    "setting": model,
                    "mode": None,
                    "teacher": None,
                    "teacher_job": None,
                    "initial_job": None,
                    "action": "initialize" if role == "initial" else "train",
                    "source_reference": None,
                    **extra,
                }
            )

        for teacher in definition["teachers"]:
            add("teacher", teacher, "teacher/" + teacher)
        for student in definition["students"]:
            initial = f"fold{fold}/initial/" + student
            add("initial", student, "initial/" + student)
            for condition in (c for c in definition["conditions"] if c["student"] == student):
                teacher = condition["teacher"]
                add(
                    "student",
                    student,
                    "student/" + student + "/" + (teacher or "alone"),
                    setting=condition["setting"],
                    mode=condition["mode"],
                    teacher=teacher,
                    initial_job=initial,
                    teacher_job=f"fold{fold}/teacher/{teacher}" if teacher else None,
                )
    approvals = approved_reuse or {}
    keys = {j["job_id"] for j in jobs}
    if not set(approvals) <= keys:
        raise ValueError("Reuse includes an unknown job")
    for job in jobs:
        if job["job_id"] in approvals:
            for dependency in [job["initial_job"], job["teacher_job"]]:
                if dependency and dependency not in approvals:
                    raise ValueError("Reused student requires approved dependencies")
            job.update(action="reuse", source_reference=approvals[job["job_id"]])
    return jobs


def completed(out, job, smoke):
    """Return the verified completion record of a job, or None if it has not run yet."""
    marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["job"] != job:
        raise ValueError("Completed job identity changed")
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
            "best.weights.h5",
            "validation_predictions.npz",
            "thresholds.json",
            "metrics.json",
            "validation_check_predictions.npz" if smoke else "test_predictions.npz",
        },
    }[job["role"]]
    if not required <= {Path(p).name for p in record["files"]}:
        raise ValueError("Missing completion artifacts")
    directory = (out / record["directory"]).resolve()
    if not directory.is_relative_to(out.resolve()):
        raise ValueError("Invalid artifact directory")
    for relative, sha in record["files"].items():
        p = (out / relative).resolve()
        if not p.is_relative_to(directory) or file_hash(p) != sha:
            raise ValueError("Completed artifact changed: " + relative)
    if job["role"] == "student":
        row = record["result"]
        if (
            row["fold"] != job["fold"]
            or row["setting"] != job["setting"]
            or row["experiment"] != "A"
        ):
            raise ValueError("Result identity changed")
        if not all(
            record.get(k) is True
            for k in [
                "shared_initialization_verified",
                "teacher_frozen_verified",
                "save_restore_verified",
            ]
        ):
            raise ValueError("Missing student invariant verification")
    return record


class Progress:
    """Live progress tracker: progress.json, latest.json and a JSONL event log."""

    def __init__(self, out, plan, smoke):
        self.out, self.plan = out, plan
        self.start = time.perf_counter()
        self.last = 0
        self.state = {
            "run_id": out.name,
            "status": "running",
            "smoke_only": smoke,
            "planned_jobs": len(plan),
            "planned_students": sum(j["role"] == "student" for j in plan),
            "max_folds": len({j["fold"] for j in plan}),
        }

    def update(self, values, force=False):
        """Merge values into the state and persist it; training updates are throttled to 5 s."""
        now = time.perf_counter()
        if (
            values.get("phase") == "training"
            and now - self.last < 5
            and values["samples"] != values["total_samples"]
        ):
            return
        self.last = now
        self.state.update(values)
        self.state["elapsed_seconds"] = now - self.start
        self.state["updated_at"] = datetime.now(timezone(timedelta(hours=9))).isoformat()
        records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in (self.out / "completed").glob("*.json")
        ]
        self.state["completed_jobs"] = len(records)
        self.state["completed_students"] = sum(r["job"]["role"] == "student" for r in records)
        self.state["completed_folds"] = sum(
            sum(r["job"]["role"] == "student" and r["job"]["fold"] == f for r in records) == 12
            for f in {j["fold"] for j in self.plan}
        )
        self.state["jobs"] = [
            {
                "job_id": j["job_id"],
                "role": j["role"],
                "action": j["action"],
                "done": any(r["job"]["job_id"] == j["job_id"] for r in records),
            }
            for j in self.plan
        ]
        _write_json(self.out / "progress.json", self.state)
        _write_json(self.out.parent / "latest.json", {"run_id": self.out.name})
        if values.get("phase") != "training":
            print(
                f"[A {self.state['completed_jobs']}/{len(self.plan)} | students {self.state['completed_students']}/{self.state['planned_students']}] "
                f"{self.state.get('job_id', '')} {self.state.get('phase', '')} epoch {self.state.get('epoch', 0)}/{self.state.get('max_epochs', 0)} "
                f"elapsed {self.state['elapsed_seconds'] / 60:.1f} min",
                flush=True,
            )
        with (self.out / "progress_events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({k: v for k, v in self.state.items() if k != "jobs"}, ensure_ascii=False)
                + "\n"
            )

    def job(self, job):
        """Record the start of a job and reset its epoch/sample counters."""
        self.update(
            {
                "job_id": job["job_id"],
                "fold": job["fold"],
                "model": job["model"],
                "setting": job["setting"],
                "phase": "job_start",
                "epoch": 0,
                "max_epochs": 0,
                "samples": 0,
                "total_samples": 0,
                "loss": None,
                "validation_loss": None,
                "best_validation_loss": None,
            }
        )


def approve_reuse(config, dataset, source):
    """Only R2 historical full runs with independently checked scientific equivalence."""
    source = Path(source).resolve()
    if not source.is_relative_to((R2 / "results/experiment_0").resolve()):
        raise ValueError("Only explicit R2 experiment 0 sources may be reused")
    from tests.verify_experiment_0 import verify

    verification = verify(source)
    if verification["smoke_only"] or verification["folds"] != 5:
        raise ValueError("A reuse requires a verified full five-fold source")
    old = json.loads((source / "config.json").read_text(encoding="utf-8"))
    old_runtime = {k: v for k, v in old["runtime"].items() if k != "environment_verification"}
    new_runtime = {k: v for k, v in config["runtime"].items() if k != "environment_verification"}
    if old_runtime != new_runtime:
        raise ValueError("Reuse runtime protocol differs")
    for key in [
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "training",
        "evaluation",
    ]:
        if old[key] != config[key]:
            raise ValueError("Reuse protocol differs: " + key)
    for name in ["cnn4", "tinycnn_f8"]:
        if old["models"][name] != config["models"][name]:
            raise ValueError("Reuse model differs")
    old_identity = json.loads((source / "identity.json").read_text(encoding="utf-8"))
    from importlib.metadata import version

    if any(version(name) != value for name, value in old_identity["versions"].items()):
        raise ValueError("Actual installed versions differ from the historical run")
    for filename in ["windows.npy", "window_index.npz", "splits.json", "normalization.json"]:
        if old_identity["prepared_files"][filename] != file_hash(dataset.directory / filename):
            raise ValueError("Reuse scientific input differs: " + filename)
    proof = json.loads(
        (R2 / "results/verification/experiment_a_preflight/preflight.json").read_text(
            encoding="utf-8"
        )
    )
    # This persisted preflight pins the reviewed original model sources and the callback-only extension.
    for filename, sha in proof["historical_files"].items():
        if file_hash(source / filename) != sha:
            raise ValueError("Protected source result changed")
    extension = proof.get("progress_extension")
    if not extension or extension["modified_sha256"] != file_hash(R2 / "models/base.py"):
        raise ValueError("Unreviewed learning code cannot reuse historical students")
    for filename in ["models/cnn4.py", "models/cnn8.py", "models/tinycnn.py", "models/__init__.py"]:
        if file_hash(R2 / filename) != old_identity["source_code_hashes"][filename]:
            raise ValueError("Historical architecture source differs")
    approved = {}
    for p in (source / "completed").glob("*.json"):
        record = json.loads(p.read_text(encoding="utf-8"))
        j = record["job"]
        f = j["fold"]
        if j["role"] == "teacher":
            key = f"fold{f}/teacher/cnn4"
        elif j["role"] == "initial":
            key = f"fold{f}/initial/tinycnn_f8"
        else:
            key = f"fold{f}/student/tinycnn_f8/" + ("alone" if j["mode"] == "alone" else "cnn4")
        approved[key] = {
            "run_directory": str(source),
            "marker": p.name,
            "marker_sha256": file_hash(p),
        }
    make_plan(config, list(range(5)), approved)
    return approved, {
        "status": "passed",
        "source": str(source),
        "verified": verification,
        "approved_jobs": len(approved),
        "trial_csv_byte_equal": old_identity["prepared_files"]["trials.csv"]
        == file_hash(dataset.directory / "trials.csv"),
        "trial_annotations_semantically_checked": True,
        "new_model_trainings": 55,
        "new_initial_states": 15,
        "approved": approved,
        "progress_extension": extension,
    }


def import_reuse(out, job):
    """Copy a verified historical job's artifacts into this run and mark it completed."""
    reference = job["source_reference"]
    source = Path(reference["run_directory"])
    marker = source / "completed" / reference["marker"]
    if file_hash(marker) != reference["marker_sha256"]:
        raise ValueError("Reuse marker changed")
    record = json.loads(marker.read_text(encoding="utf-8"))
    folder = (source / record["directory"]).resolve()
    if not folder.is_relative_to(source):
        raise ValueError("Invalid reuse path")
    for filename, sha in record["files"].items():
        path = (source / filename).resolve()
        if not path.is_relative_to(folder) or file_hash(path) != sha:
            raise ValueError("Reuse file changed")
    directory = out / f"fold_{job['fold']}" / "reused" / uuid.uuid4().hex[:8]
    shutil.copytree(folder, directory)
    details = {k: v for k, v in record.items() if k not in ["job", "directory", "files", "result"]}
    details["reuse_source"] = reference
    if job["role"] == "student":
        row = {**record["result"], "experiment": "A", "setting": job["setting"], "run_id": out.name}
        details["result"] = row
        _write_json(directory / "metrics.json", row)
    return _mark(out, job, directory, details)


def _run_fold(config, dataset, out, fold, jobs, options, progress):
    """Run or resume every job of one fold in plan order; return the student result rows."""
    import keras

    channels = config["datasets"]["kfall"]["feature_sets"]["six_axis"]
    stats = dataset.fit_normalization(fold, channels)

    def view(part):
        """Balanced six-axis fold view; truncated in smoke mode."""
        count = (
            getattr(options, part + "_windows")
            if options.smoke and part in ["train", "validation"]
            else None
        )
        return dataset.view(fold, part, channels, stats, count=count, balanced_only=True)

    train, validation = view("train"), view("validation")
    training = copy.deepcopy(config["training"])
    if options.smoke:
        training["max_epochs"] = min(options.epochs, training["max_epochs"])
    seed = config["reproducibility"]["base_seed"] + fold
    batch = training["batch_size"]
    records = {}
    caches = {}
    results = []
    for job in jobs:
        progress.job(job)
        done = completed(out, job, options.smoke)
        if done is None and job["action"] == "reuse":
            done = import_reuse(out, job)
        if done is None:
            directory = out / f"fold_{fold}" / job["role"] / job["model"] / uuid.uuid4().hex[:8]
            model = build_model(job["model"], config, train.shape, seed)
            if job["role"] == "initial":
                directory.mkdir(parents=True)
                model.save_weights(directory / "initial.weights.h5")
                done = _mark(out, job, directory, {})
            elif job["role"] == "teacher":
                result = fit(
                    model,
                    train,
                    validation,
                    training,
                    directory,
                    seed=seed,
                    progress=progress.update,
                )
                model.trainable = False
                frozen = [w.copy() for w in model.get_weights()]
                started = time.perf_counter()
                progress.update({"phase": "teacher_cache"})
                cache = predict(model, train, batch)
                cache.model_id = file_hash(result.model_path)
                cache.save(directory / "train_probability.npz")
                vc = _restore_check(model, result.model_path, validation, batch)
                vc.model_id = cache.model_id
                vc.save(directory / "validation_probability.npz")
                if not all(np.array_equal(a, b) for a, b in zip(frozen, model.get_weights())):
                    raise ValueError("Teacher BN or weights changed")
                done = _mark(
                    out,
                    job,
                    directory,
                    {
                        "history": result.history,
                        "cache_seconds": time.perf_counter() - started,
                        "teacher_frozen": True,
                        "restore_verified": True,
                    },
                )
                del result, cache, vc, frozen
            else:
                initial_path = out / records[job["initial_job"]]["directory"] / "initial.weights.h5"
                model.load_weights(initial_path)
                initial = [w.copy() for w in model.get_weights()]
                tc = caches[job["teacher"]] if job["teacher"] else None
                result = fit(
                    model,
                    train,
                    validation,
                    training,
                    directory,
                    initial_weights=initial_path,
                    teacher_predictions=tc,
                    seed=seed,
                    progress=progress.update,
                )
                progress.update({"phase": "prediction_and_evaluation"})
                started = time.perf_counter()
                val = predict(model, validation, batch)
                decision = select_threshold(val, config["evaluation"])
                evaluation = validation if options.smoke else view("test")
                prediction = _restore_check(model, result.model_path, evaluation, batch)
                sha = file_hash(result.model_path)
                val.model_id = prediction.model_id = sha
                val.save(directory / "validation_predictions.npz")
                prediction.save(
                    directory
                    / (
                        "validation_check_predictions.npz"
                        if options.smoke
                        else "test_predictions.npz"
                    )
                )
                scores = score_predictions(
                    prediction,
                    {
                        "fixed": config["evaluation"]["fixed_threshold"],
                        "selected": decision.threshold,
                    },
                    config["classes"]["positive"],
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
                    "experiment": "A",
                    "setting": job["setting"],
                    "fold": fold,
                    "dataset_id": dataset.summary["data_content_id"],
                    "split_id": dataset.summary["split_id"],
                    "normalization_id": stats["normalization_id"],
                    "weights_id": sha,
                    "parameters": model.count_params(),
                    "epochs": result.epochs,
                    "training_seconds": result.training_seconds,
                }
                for prefix, values in scores.items():
                    row.update({prefix + "_" + k: v for k, v in values.items()})
                _write_json(directory / "metrics.json", row)
                probe = build_model(job["model"], config, train.shape, seed)
                probe.load_weights(initial_path)
                if not all(np.array_equal(a, b) for a, b in zip(initial, probe.get_weights())):
                    raise ValueError("Shared student initial state differs")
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
                        "evaluation_seconds": time.perf_counter() - started,
                    },
                )
                del result, probe, initial, val, prediction, evaluation
            del model
            keras.backend.clear_session()
        records[job["job_id"]] = done
        if job["role"] == "teacher":
            folder = out / done["directory"]
            sha = file_hash(folder / "model.keras")
            caches[job["model"]] = {
                part: PredictionCache.load(folder / (part + "_probability.npz"))
                for part in ["train", "validation"]
            }
            for part, cache in caches[job["model"]].items():
                target = train if part == "train" else validation
                if (
                    cache.model_id != sha
                    or cache.fold != fold
                    or cache.part != part
                    or cache.normalization_source != stats
                ):
                    raise ValueError("Teacher cache provenance differs")
                np.testing.assert_array_equal(cache.window_ids, target.ids)
        if job["role"] == "student":
            initial_path = out / records[job["initial_job"]]["directory"] / "initial.weights.h5"
            if done["initial_weights_id"] != file_hash(initial_path):
                raise ValueError("Initial dependency changed")
            results.append(done["result"])
        progress.update({"phase": "job_complete"})
    return results


def summarize(results, folds):
    """Mean/SD per setting and paired deltas (cnn4/cnn8 vs alone, cnn8 vs cnn4) per size."""
    summary, differences, comparisons = [], [], []
    if set(folds) != set(range(5)) or len(results) != 60:
        raise ValueError("Full A summary requires 60 results")
    for setting in sorted({r["setting"] for r in results}):
        rows = sorted([r for r in results if r["setting"] == setting], key=lambda r: r["fold"])
        if [r["fold"] for r in rows] != list(range(5)):
            raise ValueError("Summary missing or duplicate folds")
        for criterion in ["fixed", "selected"]:
            item = {
                "setting": setting,
                "criterion": criterion,
                "folds": 5,
                "parameters": rows[0]["parameters"],
            }
            for metric in METRICS:
                values = [r[criterion + "_" + metric] for r in rows]
                item[metric + "_mean"] = float(np.mean(values))
                item[metric + "_sd"] = float(np.std(values, ddof=1))
            summary.append(item)
    lookup = {(r["fold"], r["setting"]): r for r in results}
    for f in [8, 4, 2, 1]:
        for right, left in [("cnn4", "alone"), ("cnn8", "alone"), ("cnn8", "cnn4")]:
            for criterion in ["fixed", "selected"]:
                for metric in METRICS:
                    deltas = []
                    for fold in folds:
                        a = lookup[(fold, f"tinycnn_f{f}|{left}")][criterion + "_" + metric]
                        b = lookup[(fold, f"tinycnn_f{f}|{right}")][criterion + "_" + metric]
                        delta = b - a
                        deltas.append(delta)
                        differences.append(
                            {
                                "student": f"tinycnn_f{f}",
                                "comparison": right + "-" + left,
                                "fold": fold,
                                "criterion": criterion,
                                "metric": metric,
                                "left": a,
                                "right": b,
                                "delta": delta,
                            }
                        )
                    comparisons.append(
                        {
                            "student": f"tinycnn_f{f}",
                            "comparison": right + "-" + left,
                            "criterion": criterion,
                            "metric": metric,
                            "mean_delta": float(np.mean(deltas)),
                            "sd_delta": float(np.std(deltas, ddof=1)),
                            "improved_folds": sum(d > 0 for d in deltas),
                            "tied_folds": sum(d == 0 for d in deltas),
                            "worse_folds": sum(d < 0 for d in deltas),
                        }
                    )
    return summary, differences, comparisons


def save_results(out, results, config, full):
    """Write fold result CSVs and timing; when full, also summaries and paired comparisons."""
    _write_csv(out / "fold_results.csv", results, config["artifacts"]["result_columns"])
    for criterion in ["fixed", "selected"]:
        fields = ["setting", "fold", *METRICS, "tu"]
        rows = [
            {
                "setting": r["setting"],
                "fold": r["fold"],
                "tu": r[criterion + "_threshold"],
                **{m: r[criterion + "_" + m] for m in METRICS},
            }
            for r in results
        ]
        _write_csv(out / f"results_{criterion}.csv", rows, fields)
    if full:
        for name, rows in zip(
            ["summary", "paired_differences", "comparison_summary"],
            summarize(results, list(range(5))),
        ):
            _write_csv(out / (name + ".csv"), rows, list(rows[0]))
    timing = []
    for p in (out / "completed").glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        j = r["job"]
        if j["role"] == "initial":
            continue
        h = json.loads((out / r["directory"] / "history.json").read_text(encoding="utf-8"))
        timing.append(
            {
                "fold": j["fold"],
                "setting": j["setting"],
                "role": j["role"],
                "reused": j["action"] == "reuse",
                "epochs": h["epochs"],
                "original_training_seconds": h["seconds"],
                "new_training_seconds": 0 if j["action"] == "reuse" else h["seconds"],
                "cache_seconds": r.get("cache_seconds", 0),
                "evaluation_seconds": r.get("evaluation_seconds", 0),
            }
        )
    if timing:
        _write_csv(out / "timing.csv", timing, list(timing[0]))


def run(plan, dataset, output_dir, options):
    """Run the plan fold by fold, saving partial results; record the outcome in run.json."""
    out = Path(output_dir)
    (out / "completed").mkdir(exist_ok=True)
    expected = make_plan(
        options.config,
        sorted({j["fold"] for j in plan}),
        {j["job_id"]: j["source_reference"] for j in plan if j["action"] == "reuse"},
    )
    if expected != plan:
        raise ValueError("Plan identity differs")
    progress = Progress(out, plan, options.smoke)
    results = []
    report = {
        "status": "running",
        "experiment": "A",
        "smoke_only": options.smoke,
        "test_data_used": not options.smoke,
        "planned_jobs": len(plan),
        "completed_folds": [],
    }
    _write_json(out / "run.json", report)
    try:
        for fold in sorted({j["fold"] for j in plan}):
            results.extend(
                _run_fold(
                    options.config,
                    dataset,
                    out,
                    fold,
                    [j for j in plan if j["fold"] == fold],
                    options,
                    progress,
                )
            )
            report["completed_folds"].append(fold)
            save_results(out, results, options.config, False)
            _write_json(out / "run.json", report)
        if len(results) != sum(j["role"] == "student" for j in plan) or len(
            {(r["fold"], r["setting"]) for r in results}
        ) != len(results):
            raise ValueError("A results missing or duplicated")
        save_results(out, results, options.config, not options.smoke)
        report.update(
            status="passed",
            result_rows=len(results),
            results=results,
            full_summary_generated=not options.smoke,
        )
        progress.update({"status": "passed", "phase": "finished"})
    except (Exception, KeyboardInterrupt) as error:
        report.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=str(error),
        )
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        progress.update({"status": report["status"], "phase": "stopped", "error": str(error)})
    _write_json(out / "run.json", report)
    return report
