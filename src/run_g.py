"""Run G in an isolated output tree; F's watched files remain untouched."""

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
from experiments.experiment_g import plan, run, validate_config, verify_prepared_pair
from preprocessing.kfall import file_hash, load, verify_sources
from run import configure_runtime

R2 = Path(__file__).resolve().parent
ROOT = R2.parent
CONFIG = R2 / "configs/experiment_g.json"
RESULTS = R2 / "results/experiment_g"
SOURCES = [
    "run.py",
    "run_g.py",
    "experiments/experiment_0.py",
    "experiments/experiment_e.py",
    "experiments/experiment_g.py",
    "models/__init__.py",
    "models/base.py",
    "models/cnn4.py",
    "models/tinycnn.py",
    "preprocessing/kfall.py",
    "preprocessing/window_gate.py",
    "tests/verify_experiment_g.py",
    "tests/test_experiment_g_gate.py",
]


def read(path):
    """Load a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot(out):
    """Copy the watched sources, config and optional plan into the run folder."""
    target = out / "reproducibility/src"
    for name in [*SOURCES, "configs/experiment_g.json"]:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R2 / name, destination)
    if (ROOT / "docs/실험G_순차실행계획.md").exists():  # private plan, optional
        shutil.copy2(
            ROOT / "docs/실험G_순차실행계획.md", out / "reproducibility/실험G_순차실행계획.md"
        )


def main():
    """Dry-run or run G in smoke/full mode; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "smoke", "full"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-windows", type=int, default=32)
    parser.add_argument("--validation-windows", type=int, default=32)
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir and args.resume_dir:
        parser.error("Use output-dir or resume-dir")
    if args.epochs <= 0 or min(args.train_windows, args.validation_windows) < 4:
        parser.error("Invalid smoke settings")
    config = read(CONFIG)
    validate_config(config)
    six_path = (CONFIG.parent / config["student_prepared_dir"]).resolve()
    nine_path = (CONFIG.parent / config["prepared_dir"]).resolve()
    six = load(six_path)
    nine = load(nine_path, config)
    verify_sources(six_path, ROOT)
    verify_sources(nine_path, ROOT)
    pair = verify_prepared_pair(six, nine)
    versions = configure_runtime(config)
    args.folds = args.folds or ([0] if args.smoke else list(range(5)))
    if len(args.folds) != len(set(args.folds)) or not set(args.folds) <= set(range(5)):
        parser.error("Invalid fold list")
    if args.full and set(args.folds) != set(range(5)):
        parser.error("G full requires all five folds")
    jobs = plan(args.folds)
    if args.full and (len(jobs) != 70 or sum(j["role"] == "student" for j in jobs) != 45):
        raise ValueError("G full plan count differs")
    sources = {name: file_hash(R2 / name) for name in SOURCES}
    identity = {
        "config_sha256": file_hash(CONFIG),
        "versions": versions,
        "python": sys.version,
        "platform": platform.platform(),
        "source_code_hashes": sources,
        "prepared": {
            str(path): {
                name: file_hash(path / name)
                for name in (
                    "summary.json",
                    "windows.npy",
                    "window_index.npz",
                    "splits.json",
                    "normalization.json",
                    "trials.csv",
                )
            }
            for path in (six_path, nine_path)
        },
        "prepared_pair": pair,
        "mode": "smoke" if args.smoke else "full",
        "folds": args.folds,
        "epochs": args.epochs if args.smoke else None,
        "train_windows": args.train_windows if args.smoke else None,
        "validation_windows": args.validation_windows if args.smoke else None,
    }
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_passed",
                    "jobs": len(jobs),
                    "students": sum(j["role"] == "student" for j in jobs),
                    "teachers": sum(j["role"] == "teacher" for j in jobs),
                    "prepared_pair": pair,
                }
            )
        )
        return 0
    if args.full:
        if args.smoke_report is None:
            raise ValueError("G full requires a verified G smoke report")
        from tests.verify_experiment_g import verify

        proof = verify(args.smoke_report)
        old = read(args.smoke_report / "identity.json")
        for key in (
            "config_sha256",
            "versions",
            "python",
            "platform",
            "source_code_hashes",
            "prepared",
            "prepared_pair",
        ):
            if old[key] != identity[key]:
                raise ValueError("G smoke identity differs: " + key)
        if (
            not proof["smoke_only"]
            or proof["student_results"] != 9
            or proof["teacher_results"] != 2
        ):
            raise ValueError("G smoke conditions incomplete")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.resume_dir:
        out = args.resume_dir.resolve()
        if not out.is_relative_to(RESULTS.resolve()) or read(out / "identity.json") != identity:
            raise ValueError("G resume identity differs")
    else:
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_KST_")
        out = (
            args.output_dir.resolve()
            if args.output_dir
            else RESULTS / (identity["mode"] + "_" + stamp + uuid.uuid4().hex[:8])
        )
        if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve():
            raise ValueError("G output outside G results")
        out.mkdir()
        _write_json(out / "identity.json", identity)
        _write_json(out / "config.json", config)
        _write_json(out / "execution_plan.json", jobs)
        snapshot(out)
    lock = out / "execution.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    _write_json(RESULTS / "latest.json", {"run_id": out.name})
    print("Run directory: " + str(out), flush=True)
    try:
        report = run(config, six, nine, out, args)
        if any(file_hash(R2 / name) != sha for name, sha in sources.items()):
            raise ValueError("G source changed during execution")
    except BaseException as error:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        _write_json(
            out / "run.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "experiment": "G",
                "error": repr(error),
                "smoke_only": args.smoke,
                "test_data_used": not args.smoke,
            },
        )
        raise
    finally:
        lock.unlink()
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_dir": str(out),
                "student_results": report["student_results"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
