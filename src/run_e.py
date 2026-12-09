"""Reproducible Experiment E runner; C/D artifacts are read-only reuse sources."""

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
from experiments.experiment_e import plan, read, review_reuse, run, validate_config
from preprocessing.kfall import file_hash, load
from preprocessing.kfall import verify_sources as verify_kfall_sources
from preprocessing.sisfall import SisFallDataset
from preprocessing.sisfall import verify_sources as verify_sisfall_sources
from preprocessing.sisfall_e import SisFallNineDataset
from run import configure_runtime

R2 = Path(__file__).resolve().parent
ROOT = R2.parent
RESULTS = R2 / "results/experiment_e"
CONFIG = R2 / "configs/experiment_e.json"
SOURCES = [
    "run.py",
    "run_e.py",
    "experiments/experiment_0.py",
    "experiments/experiment_e.py",
    "models/__init__.py",
    "models/base.py",
    "models/cnn4.py",
    "models/tinycnn.py",
    "preprocessing/kfall.py",
    "preprocessing/sisfall.py",
    "preprocessing/sisfall_e.py",
    "monitor/monitor_b.py",
    "monitor/monitor_e.py",
    "tests/verify_experiment_0.py",
    "tests/verify_experiment_e.py",
]


def snapshot(out):
    """Copy the watched sources, config and optional notes into the run folder."""
    destination = out / "reproducibility/src"
    for name in SOURCES + ["configs/experiment_e.json"]:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R2 / name, target)
    instructions = out / "reproducibility/instructions"
    instructions.mkdir(parents=True)
    for name in ("구현시 주의사항.md", "Todo.md", "log.md"):
        if (ROOT / name).exists():  # private notes are not part of the public repository
            shutil.copy2(ROOT / name, instructions / name)
    if (ROOT / "docs/실험E_순차실행계획.md").exists():
        shutil.copy2(ROOT / "docs/실험E_순차실행계획.md", instructions / "실험E_순차실행계획.md")


def main():
    """Dry-run or run E in smoke/full mode; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "smoke", "full"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-windows", type=int, default=128)
    parser.add_argument("--validation-windows", type=int, default=128)
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir and args.resume_dir:
        parser.error("Use output-dir or resume-dir")
    if args.epochs <= 0 or min(args.train_windows, args.validation_windows) < 2:
        parser.error("Invalid smoke settings")
    config = read(CONFIG)
    validate_config(config)
    kfall_path = (CONFIG.parent / config["student_prepared_dir"]).resolve()
    nine_kfall_path = (CONFIG.parent / config["prepared_dir"]).resolve()
    sisfall_path = (ROOT / config["sisfall"]["prepared_dir"]).resolve()
    nine_path = (ROOT / config["sisfall_nine_prepared_dir"]).resolve()
    kfall = load(kfall_path)
    kfall9 = load(nine_kfall_path, config)
    sisfall = SisFallDataset(sisfall_path, config)
    sisfall9 = SisFallNineDataset(nine_path, sisfall_path)
    verify_kfall_sources(kfall_path, ROOT)
    verify_kfall_sources(nine_kfall_path, ROOT)
    verify_sisfall_sources(sisfall_path)
    versions = configure_runtime(config)
    if versions["tensorflow"].split(".")[:2] != ["2", "21"] or versions["keras"].split(".")[:2] != [
        "3",
        "12",
    ]:
        raise ValueError("E TensorFlow/Keras versions differ")
    from importlib.metadata import version

    versions["scipy"] = version("scipy")
    if versions["scipy"] != "1.15.3":
        raise ValueError("E SciPy resampling version differs")
    args.folds = args.folds or ([0] if args.smoke else list(range(5)))
    if len(args.folds) != len(set(args.folds)) or not set(args.folds) <= set(range(5)):
        parser.error("Invalid KFall folds")
    if args.full and set(args.folds) != set(range(5)):
        parser.error("E full requires five folds")
    reuse = review_reuse(config, kfall, kfall9, sisfall) if not args.smoke else None
    jobs = plan(args.folds, bool(reuse))
    if args.full and (len(jobs) != 62 or sum(j["role"] == "student" for j in jobs) != 45):
        raise ValueError("E full plan size differs")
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
                )
            }
            for path in (kfall_path, nine_kfall_path, sisfall_path, nine_path)
        },
        "reuse_approval": reuse,
        "mode": "smoke" if args.smoke else "full",
        "folds": args.folds,
        "epochs": args.epochs if args.smoke else None,
        "train_windows": args.train_windows if args.smoke else None,
        "validation_windows": args.validation_windows if args.smoke else None,
    }
    if args.dry_run:
        destination = R2 / "results/verification/experiment_e_preflight/dry_run.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_json(destination, {"identity": identity, "plan": jobs, "training_started": False})
        print(
            json.dumps(
                {
                    "status": "dry_run_passed",
                    "jobs": len(jobs),
                    "reuse_jobs": sum(j["action"] == "reuse" for j in jobs),
                    "new_trainings": sum(j["action"] == "train" for j in jobs),
                }
            )
        )
        return 0
    if args.full:
        if args.smoke_report is None:
            raise ValueError("E full requires verified smoke report")
        from tests.verify_experiment_e import verify

        proof = verify(args.smoke_report)
        old = read(args.smoke_report / "identity.json")
        for key in (
            "config_sha256",
            "versions",
            "python",
            "platform",
            "source_code_hashes",
            "prepared",
        ):
            if identity[key] != old[key]:
                raise ValueError("E smoke identity differs: " + key)
        if not proof["smoke_only"] or proof["student_results"] != 9 or proof["test_data_used"]:
            raise ValueError("E smoke gate differs")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.resume_dir:
        out = args.resume_dir.resolve()
        if not out.is_relative_to(RESULTS.resolve()) or read(out / "identity.json") != identity:
            raise ValueError("E resume identity differs")
    else:
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_KST_")
        out = (
            args.output_dir.resolve()
            if args.output_dir
            else RESULTS / (("smoke_" if args.smoke else "full_") + stamp + uuid.uuid4().hex[:8])
        )
        if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve():
            raise ValueError("E output must be inside E results")
        out.mkdir()
        _write_json(out / "identity.json", identity)
        _write_json(out / "config.json", config)
        _write_json(out / "execution_plan.json", jobs)
        _write_json(out / "reuse_approval.json", reuse or {})
        snapshot(out)
    lock = out / "execution.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    _write_json(RESULTS / "latest.json", {"run_id": out.name})
    args.config = config
    print("Run directory: " + str(out), flush=True)
    try:
        report = run(config, kfall, kfall9, sisfall, sisfall9, out, args, reuse)
        if any(file_hash(R2 / name) != sha for name, sha in sources.items()):
            raise ValueError("E source changed during execution")
    except BaseException as error:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        _write_json(
            out / "run.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "experiment": "E",
                "smoke_only": args.smoke,
                "test_data_used": not args.smoke,
                "error": repr(error),
            },
        )
        if (out / "progress.json").exists():
            state = read(out / "progress.json")
            state.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=repr(error),
            )
            _write_json(out / "progress.json", state)
        raise
    finally:
        lock.unlink()
    print(
        json.dumps(
            {
                "status": report["status"],
                "result_rows": report["result_rows"],
                "output_dir": str(out),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
