"""Run Experiment D in its own output tree without modifying 0/A/B/C."""

import argparse
import json
import os
import platform
import shutil
import sys
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from experiments.experiment_0 import _write_json
from experiments.experiment_d import make_plan, run, validate_config
from experiments.experiment_d_reuse import approve_reuse
from preprocessing.kfall import file_hash, load, verify_sources
from run import configure_runtime

R2 = Path(__file__).resolve().parent
ROOT = R2.parent
RESULTS = R2 / "results/experiment_d"
SOURCES = [
    "run.py",
    "run_d.py",
    "experiments/experiment_0.py",
    "experiments/experiment_d.py",
    "experiments/experiment_d_reuse.py",
    "models/__init__.py",
    "models/base.py",
    "models/cnn4.py",
    "models/tinycnn.py",
    "preprocessing/kfall.py",
    "tests/verify_experiment_d.py",
    "tests/protect_experiment_d.py",
    "monitor/monitor_d.py",
]


def read(path):
    """Load a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot(out):
    """Copy the watched sources, config and optional plan into the run folder."""
    target = out / "reproducibility/src"
    for name in SOURCES:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R2 / name, destination)
    shutil.copy2(R2 / "configs/experiment_d.json", target / "experiment_d.json")
    if (ROOT / "docs/실험D_순차실행계획.md").exists():  # private plan, optional
        shutil.copy2(
            ROOT / "docs/실험D_순차실행계획.md", out / "reproducibility/실험D_순차실행계획.md"
        )


def main():
    """Dry-run or run D in smoke/full mode; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ["dry-run", "smoke", "full"]:
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-windows", type=int, default=1024)
    parser.add_argument("--validation-windows", type=int, default=512)
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.resume_dir and args.output_dir:
        parser.error("Use resume-dir or output-dir")
    if args.epochs <= 0 or min(args.train_windows, args.validation_windows) < 2:
        parser.error("Invalid smoke sample or epoch count")
    config_path = R2 / "configs/experiment_d.json"
    config = read(config_path)
    validate_config(config)
    prepared = (config_path.parent / config["prepared_dir"]).resolve()
    dataset = load(prepared, config)
    verify_sources(prepared, ROOT)
    versions = configure_runtime(config)
    folds = args.folds or ([0] if args.smoke else list(range(5)))
    if len(set(folds)) != len(folds) or not set(folds) <= set(range(5)):
        parser.error("Invalid folds")
    if args.full and set(folds) != set(range(5)):
        parser.error("D full requires five folds")
    os.environ["PYTHONIOENCODING"] = "utf-8"
    approved, review = approve_reuse(config, dataset)
    if args.smoke:
        approved = {}
    plan = make_plan(config, folds, approved)
    if args.full and (
        len(plan) != 90 or len(approved) != 75 or sum(j["action"] == "train" for j in plan) != 15
    ):
        raise ValueError("D full work count differs")
    sources = {name: file_hash(R2 / name) for name in SOURCES}
    identity = {
        "config_sha256": file_hash(config_path),
        "versions": versions,
        "python": sys.version,
        "platform": platform.platform(),
        "source_code_hashes": sources,
        "prepared_directory": str(prepared),
        "prepared_files": {
            name: file_hash(prepared / name)
            for name in [
                "windows.npy",
                "window_index.npz",
                "splits.json",
                "normalization.json",
                "trials.csv",
            ]
        },
        "reuse_approval": approved,
        "mode": "smoke" if args.smoke else "full",
        "folds": folds,
        "epochs": args.epochs if args.smoke else None,
        "train_windows": args.train_windows if args.smoke else None,
        "validation_windows": args.validation_windows if args.smoke else None,
    }
    if args.dry_run:
        destination = R2 / "results/verification/experiment_d_preflight/dry_run.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_json(
            destination,
            {"identity": identity, "reuse_review": review, "plan": plan, "training_started": False},
        )
        print(
            json.dumps(
                {
                    "status": "dry_run_passed",
                    "jobs": len(plan),
                    "reuse_jobs": len(approved),
                    "new_trainings": sum(j["action"] == "train" for j in plan),
                }
            )
        )
        return 0
    if args.full:
        if args.smoke_report is None:
            raise ValueError("D full requires verified smoke")
        from tests.verify_experiment_d import verify

        proof = verify(args.smoke_report)
        smoke = read(args.smoke_report / "identity.json")
        for key in [
            "config_sha256",
            "versions",
            "python",
            "source_code_hashes",
            "prepared_directory",
            "prepared_files",
        ]:
            if smoke[key] != identity[key]:
                raise ValueError("D smoke identity differs: " + key)
        if not proof["smoke_only"] or proof["student_results"] != 12 or proof["test_data_used"]:
            raise ValueError("D smoke did not test all 12 students")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.resume_dir:
        out = args.resume_dir.resolve()
        if not out.is_relative_to(RESULTS.resolve()) or read(out / "identity.json") != identity:
            raise ValueError("D resume identity differs")
    else:
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_KST_")
        out = (
            args.output_dir.resolve()
            if args.output_dir
            else RESULTS / (identity["mode"] + "_" + stamp + uuid.uuid4().hex[:8])
        )
        if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve():
            raise ValueError("D output must be inside D results")
        out.mkdir()
        _write_json(out / "identity.json", identity)
        _write_json(out / "config.json", config)
        _write_json(out / "execution_plan.json", plan)
        _write_json(out / "reuse_approval.json", review)
        snapshot(out)
    lock = out / "execution.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    _write_json(RESULTS / "latest.json", {"run_id": out.name})
    args.config = config
    print("Run directory: " + str(out), flush=True)
    try:
        report = run(plan, dataset, out, args)
        if any(file_hash(R2 / name) != sha for name, sha in sources.items()):
            raise ValueError("D source changed during execution")
    except BaseException as error:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        report = {
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "experiment": "D",
            "error": repr(error),
            "smoke_only": args.smoke,
        }
        _write_json(out / "run.json", report)
        if (out / "progress.json").is_file():
            progress = read(out / "progress.json")
            progress.update(status=report["status"], error=repr(error))
            _write_json(out / "progress.json", progress)
        raise
    finally:
        lock.unlink()
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_dir": str(out),
                "result_rows": report.get("result_rows"),
            }
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
