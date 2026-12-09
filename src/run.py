"""Explicit experiment selection; no training occurs without smoke/full choice."""

import argparse
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

R2 = Path(__file__).resolve().parent
PROJECT = R2.parent


def parse_args():
    """Parse and validate command-line options for experiments 0/A/B."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["0", "A", "B"], required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prepared-dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--prepare", action="store_true", help="Prepare and verify raw KFall only; no training"
    )
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument(
        "--dry-run", action="store_true", help="Verify inputs and plan without learning"
    )
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--train-windows", type=int, default=1024)
    parser.add_argument("--validation-windows", type=int, default=512)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--smoke-report",
        type=Path,
        help="Verified current all-condition smoke required before A/B full training",
    )
    parser.add_argument("--no-reuse", action="store_true", help="Train every A model anew")
    args = parser.parse_args()
    if args.prepare and (args.resume_dir or args.output_dir or args.folds or args.epochs):
        parser.error("Preparation uses --prepared-dir only; training options are not applicable")
    if args.resume_dir is not None and args.output_dir is not None:
        parser.error("Choose output-dir for a new run or resume-dir for an existing run")
    if (
        min(args.train_windows, args.validation_windows) < 2
        or args.epochs is not None
        and args.epochs <= 0
    ):
        parser.error("Sample sizes and epochs must be positive")
    if args.full and args.epochs is not None:
        parser.error("Full training epochs come from the fixed configuration")
    if args.smoke and args.epochs is None:
        args.epochs = 2
    return args


def load_config(path):
    """Load an experiment config and check required fields and decision rules."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in [
        "paths",
        "runtime",
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "models",
        "training",
        "evaluation",
        "experiments",
        "artifacts",
        "prepared_dir",
    ]:
        if field not in config:
            raise ValueError("Missing configuration: " + field)
    if (
        config["experiments"]["enabled"] not in [["0"], ["A"], ["B"]]
        or config["runtime"]["device"] != "CPU"
    ):
        raise ValueError("Current R2 supports CPU experiments 0/A/B only")
    if config["experiments"]["enabled"] == ["A"]:
        from experiments.experiment_a import validate_config

        validate_config(config)
    if config["experiments"]["enabled"] == ["B"]:
        from experiments.experiment_b import validate_config

        validate_config(config)
    if (
        config["evaluation"]["selection_source"] != "validation"
        or config["evaluation"]["positive_operator"] != ">"
    ):
        raise ValueError("Unsupported selection or decision rule")
    if len(config["classes"]["names"]) != 2 or len(set(config["classes"]["names"])) != 2:
        raise ValueError("Two distinct classes are required")
    if config["classes"]["positive"] not in config["classes"]["names"]:
        raise ValueError("Unknown positive class")
    return config


def configure_runtime(config):
    """Force deterministic CPU execution, check pinned versions and seed; return versions."""
    temporary = R2 / "results/.runtime_temp"
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(temporary)
    os.environ["TEMP"] = str(temporary)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import keras
    import tensorflow as tf

    versions = {
        name: metadata.version(name)
        for name in ["tensorflow", "keras", "numpy", "scikit-learn", "pandas", "openpyxl"]
    }
    for name, required in config["runtime"]["required_versions"].items():
        if versions[name].split(".")[: len(required.split("."))] != required.split("."):
            raise ValueError("Runtime version differs: " + name)
    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(config["reproducibility"]["base_seed"])
    return versions


def main():
    """Prepare data, dry-run, or run a smoke/full experiment; return the exit code."""
    args = parse_args()
    if args.experiment not in ["0", "A", "B"]:
        raise NotImplementedError(
            "R2 experiment " + args.experiment + " is not implemented or verified yet"
        )
    path = (
        args.config or R2 / ("configs/experiment_" + args.experiment.lower() + ".json")
    ).resolve()
    config = load_config(path)
    if config["experiments"]["enabled"] != [args.experiment]:
        raise ValueError("Experiment and config differ")
    from experiments.experiment_0 import _write_json
    from preprocessing.kfall import file_hash, load, prepare, verify_sources

    if args.experiment == "A":
        from experiments.experiment_a import approve_reuse, make_plan, run
    elif args.experiment == "B":
        from experiments.experiment_b import make_plan, run
    else:
        from experiments.experiment_0 import make_plan, run
    prepared = (args.prepared_dir or path.parent / config["prepared_dir"]).resolve()
    if not prepared.is_relative_to(PROJECT):
        raise ValueError("Prepared data must be within this project")
    if args.prepare:
        print(json.dumps(prepare(config, prepared, PROJECT), ensure_ascii=False))
        return 0
    if not (prepared / "summary.json").is_file():
        raise ValueError(
            "Verified prepared data missing. Run: python src/run.py --experiment 0 --prepare"
        )
    dataset = load(prepared, config)
    verify_sources(prepared, PROJECT)
    versions = configure_runtime(config)
    folds = args.folds or ([dataset.folds[0]] if args.smoke else dataset.folds)
    if any(f not in dataset.folds for f in folds):
        raise ValueError("Unknown fold")
    if len(set(folds)) != len(folds):
        raise ValueError("Duplicate folds")
    if args.full and set(folds) != set(dataset.folds):
        raise ValueError("Full execution requires all configured folds")
    approvals = {}
    reuse_report = {"status": "not_requested", "approved": {}}
    if args.experiment == "A" and not args.smoke and not args.no_reuse:
        approvals, reuse_report = approve_reuse(
            config, dataset, (path.parent / config["reuse_source"]).resolve()
        )
    plan = (
        make_plan(config, folds, approvals) if args.experiment == "A" else make_plan(config, folds)
    )
    base = (PROJECT / config["paths"]["output_root"]).resolve()
    if not base.is_relative_to((R2 / "results").resolve()):
        raise ValueError("Output root must be within src/results")
    base.mkdir(parents=True, exist_ok=True)
    identity = {
        "config_sha256": file_hash(path),
        "prepared_directory": str(prepared),
        "prepared_files": {
            p.name: file_hash(p)
            for p in prepared.iterdir()
            if p.name
            in [
                "windows.npy",
                "window_index.npz",
                "splits.json",
                "normalization.json",
                "trials.csv",
            ]
        },
        "source_code_hashes": {
            p.relative_to(R2).as_posix(): file_hash(p)
            for p in R2.rglob("*.py")
            if not {"results", "tests"} & set(p.relative_to(R2).parts)
        },
        "versions": versions,
        "mode": "smoke" if args.smoke else "full",
        "folds": folds,
        "epochs": args.epochs,
        "train_windows": args.train_windows if args.smoke else None,
        "validation_windows": args.validation_windows if args.smoke else None,
    }
    if args.experiment == "A":
        identity["reuse_approval"] = reuse_report
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_passed",
                    "training_started": False,
                    "jobs": len(plan),
                    "new_training_jobs": sum(j["action"] == "train" for j in plan),
                    "reuse_jobs": len(approvals),
                },
                ensure_ascii=False,
            )
        )
        preflight = R2 / (
            "results/verification/experiment_" + args.experiment.lower() + "_preflight"
        )
        preflight.mkdir(parents=True, exist_ok=True)
        _write_json(preflight / "dry_run.json", {"identity": identity, "plan": plan})
        return 0
    if args.experiment in ["A", "B"] and args.full:
        if not args.smoke_report:
            raise ValueError(
                args.experiment
                + " full requires --smoke-report pointing to a verified current smoke run"
            )
        if args.experiment == "A":
            from tests.verify_experiment_a import verify
        else:
            from tests.verify_experiment_b import verify
        verified = verify(args.smoke_report)
        smoke_identity = json.loads(
            (args.smoke_report / "identity.json").read_text(encoding="utf-8")
        )
        for field in [
            "config_sha256",
            "prepared_directory",
            "prepared_files",
            "source_code_hashes",
            "versions",
        ]:
            if smoke_identity[field] != identity[field]:
                raise ValueError("Smoke gate identity changed: " + field)
        expected_students = 12 if args.experiment == "A" else 3
        if (
            not verified["smoke_only"]
            or verified["student_results"] != expected_students
            or verified["test_data_used"]
        ):
            raise ValueError(
                args.experiment + " full requires all-condition test-free smoke verification"
            )
    if args.resume_dir:
        out = args.resume_dir.resolve()
        if (
            not out.is_relative_to(base.resolve())
            or json.loads((out / "identity.json").read_text(encoding="utf-8")) != identity
        ):
            raise ValueError("Resume code/config/data/runtime identity differs")
    else:
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_KST_")
        out = (
            args.output_dir.resolve()
            if args.output_dir
            else base / (identity["mode"] + "_" + stamp + uuid.uuid4().hex[:8])
        )
        if not out.is_relative_to(base) or out == base:
            raise ValueError("New output directory must be within the experiment output root")
        out.mkdir()
        _write_json(out / "identity.json", identity)
        _write_json(out / "config.json", config)
        _write_json(out / "execution_plan.json", plan)
        if args.experiment == "A":
            _write_json(out / "reuse_approval.json", reuse_report)
    args.config = config
    lock = out / "execution.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    print("Run directory: " + str(out), flush=True)
    try:
        report = run(plan, dataset, out, args)
    finally:
        lock.unlink()
    if any(file_hash(R2 / name) != sha for name, sha in identity["source_code_hashes"].items()):
        report.update(status="failed", error="Source code changed during execution")
        _write_json(out / "run.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_dir": str(out),
                "smoke_only": args.smoke,
                "result_rows": report.get("result_rows"),
                "error": report.get("error"),
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
