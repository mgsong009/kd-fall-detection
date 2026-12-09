"""Run C without changing the execution or learning code for 0/A/B."""

import argparse
import json
import os
import platform
import shutil
import sys
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

R2 = Path(__file__).resolve().parent
ROOT = R2.parent

from experiments.experiment_0 import _write_json
from experiments.experiment_c import approve_reuse, make_plan, read, run
from preprocessing.kfall import file_hash, load
from preprocessing.kfall import verify_sources as verify_kfall_sources
from preprocessing.sisfall import SisFallDataset, prepare, verify_sources
from run import configure_runtime


def load_config(path):
    """Load the C config and require the baseline protocol and fixed C definition."""
    config = read(path)
    base = read(R2 / "configs/experiment_0.json")
    for field in [
        "runtime",
        "datasets",
        "preprocessing",
        "reproducibility",
        "classes",
        "models",
        "training",
        "evaluation",
    ]:
        if config[field] != base[field]:
            raise ValueError("C must retain the baseline protocol: " + field)
    definition = config["experiments"]["definitions"]["C"]
    if (
        config["experiments"]["enabled"] != ["C"]
        or definition["training_subject_counts"] != [1, 2, 4, 8, "all"]
        or definition["student_modes"] != ["alone", "distilled"]
        or definition["teacher"] != {"model": "cnn4", "dataset": "sisfall", "features": "six_axis"}
        or definition["student"]
        != {"model": "tinycnn_f8", "dataset": "kfall", "features": "six_axis"}
        or config["sisfall"]["validation_fraction"] != 0.15
    ):
        raise ValueError("Unsupported C experiment definition")
    return config


def snapshot(out, config_path):
    """Copy the source tree, available planning notes and the config into the run folder."""
    destination = out / "reproducibility/src"
    for path in R2.rglob("*"):
        relative = path.relative_to(R2)
        if (
            path.is_file()
            and not {"results", "__pycache__"} & set(relative.parts)
            and path.suffix in [".py", ".json", ".txt"]
        ):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    docs = out / "reproducibility/instructions"
    docs.mkdir(parents=True)
    for path in [
        ROOT / "구현시 주의사항.md",
        ROOT / "docs/W4_개요.pdf",
        ROOT / "docs/실험C_실행계획.md",
    ]:
        if path.exists():  # private planning notes are not part of the public repository
            shutil.copy2(path, docs / path.name)
    shutil.copy2(config_path, out / "config.json")


def main():
    """Prepare SisFall, dry-run, or run C in smoke/full mode; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ["prepare", "smoke", "full", "dry-run"]:
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--config", type=Path, default=R2 / "configs/experiment_c.json")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-windows", type=int, default=128)
    parser.add_argument("--validation-windows", type=int, default=128)
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--no-reuse", action="store_true")
    options = parser.parse_args()
    if options.output_dir and options.resume_dir:
        parser.error("Specify output-dir or resume-dir")
    if options.epochs <= 0 or min(options.train_windows, options.validation_windows) < 2:
        parser.error("Positive epochs and at least two smoke windows required")
    config_path = options.config.resolve()
    config = load_config(config_path)
    sis_path = (ROOT / config["sisfall"]["prepared_dir"]).resolve()
    if options.prepare:
        summary = prepare(config, sis_path)
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in ["status", "trial_count", "window_count", "fall_windows", "warnings"]
                }
            )
        )
        return 0
    sisfall = SisFallDataset(sis_path, config)
    verify_sources(sis_path)
    kfall_path = (config_path.parent / config["prepared_dir"]).resolve()
    kfall = load(kfall_path)
    for key in ["datasets", "preprocessing", "reproducibility", "classes"]:
        if kfall.summary["effective_config"][key] != config[key]:
            raise ValueError("KFall reuse protocol differs: " + key)
    verify_kfall_sources(kfall_path, ROOT)
    versions = configure_runtime(config)
    versions["scipy"] = version("scipy")
    if versions["scipy"] != "1.15.3":
        raise ValueError("C resampling requires the pinned scipy==1.15.3")
    options.folds = options.folds or ([kfall.folds[0]] if options.smoke else kfall.folds)
    if len(set(options.folds)) != len(options.folds) or not set(options.folds) <= set(kfall.folds):
        parser.error("Invalid or duplicate folds")
    if options.full and set(options.folds) != set(kfall.folds):
        parser.error("Full C requires all five folds")
    reuse = approve_reuse(config, kfall, enabled=not options.no_reuse)
    sources = {
        p.relative_to(R2).as_posix(): file_hash(p)
        for p in R2.rglob("*.py")
        if not {"results", "__pycache__"} & set(p.relative_to(R2).parts)
    }
    identity = {
        "config_sha256": file_hash(config_path),
        "versions": versions,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "requirements_c_sha256": file_hash(R2 / "requirements_c.txt"),
            "thread_environment": {
                name: os.environ.get(name)
                for name in [
                    "OMP_NUM_THREADS",
                    "TF_NUM_INTRAOP_THREADS",
                    "TF_NUM_INTEROP_THREADS",
                    "TF_ENABLE_ONEDNN_OPTS",
                ]
            },
        },
        "source_code_hashes": sources,
        "kfall_directory": str(kfall_path),
        "sisfall_directory": str(sis_path),
        "kfall_summary_sha256": file_hash(kfall_path / "summary.json"),
        "sisfall_summary_sha256": file_hash(sis_path / "summary.json"),
        "mode": "smoke" if options.smoke else "full",
        "folds": options.folds,
        "smoke_epochs": options.epochs if options.smoke else None,
        "train_windows": options.train_windows if options.smoke else None,
        "validation_windows": options.validation_windows if options.smoke else None,
        "reuse": reuse,
    }
    if options.dry_run:
        target = R2 / "results/verification/experiment_c_preflight/dry_run.json"
        _write_json(
            target,
            {"identity": identity, "plan": make_plan(options.folds), "training_started": False},
        )
        print(
            json.dumps(
                {
                    "status": "dry_run_passed",
                    "reusable_baselines": len(reuse["alone"]),
                    "reusable_initial_states": len(reuse["initial"]),
                }
            )
        )
        return 0
    if options.full:
        if not options.smoke_report:
            raise ValueError("Full C requires a verified all-condition smoke report")
        from tests.verify_experiment_c import verify

        proof = verify(options.smoke_report)
        old = read(options.smoke_report / "identity.json")
        for key in [
            "config_sha256",
            "versions",
            "source_code_hashes",
            "kfall_summary_sha256",
            "sisfall_summary_sha256",
        ]:
            if identity[key] != old[key]:
                raise ValueError("C smoke gate identity differs: " + key)
        if not proof["smoke_only"] or proof["student_results"] != 10 or proof["test_data_used"]:
            raise ValueError("C smoke gate requires all 10 conditions and no test data")
    base = (ROOT / config["paths"]["output_root"]).resolve()
    if base != R2 / "results/experiment_c":
        raise ValueError("C output root differs")
    base.mkdir(parents=True, exist_ok=True)
    if options.resume_dir:
        out = options.resume_dir.resolve()
        if not out.is_relative_to(base) or read(out / "identity.json") != identity:
            raise ValueError("C resume identity differs")
    else:
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_KST_")
        out = (
            options.output_dir.resolve()
            if options.output_dir
            else base / (identity["mode"] + "_" + stamp + uuid.uuid4().hex[:8])
        )
        if not out.is_relative_to(base) or out == base:
            raise ValueError("C output must be inside C results")
        out.mkdir()
        _write_json(out / "identity.json", identity)
        _write_json(out / "execution_plan.json", make_plan(options.folds))
        snapshot(out, config_path)
    lock = out / "execution.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    _write_json(base / "latest.json", {"run_id": out.name})
    _write_json(
        out / "run.json",
        {
            "status": "running",
            "experiment": "C",
            "smoke_only": options.smoke,
            "test_data_used": not options.smoke,
        },
    )
    print("Run directory: " + str(out), flush=True)
    try:
        report = run(config, kfall, sisfall, out, options, reuse)
        for name, sha in sources.items():
            if file_hash(R2 / name) != sha:
                raise ValueError("C execution source changed during learning: " + name)
    except BaseException as error:
        _write_json(
            out / "run.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "experiment": "C",
                "smoke_only": options.smoke,
                "test_data_used": not options.smoke,
                "error": repr(error),
            },
        )
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        if (out / "progress.json").exists():
            state = read(out / "progress.json")
            state.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=repr(error),
                updated_at=datetime.now(timezone(timedelta(hours=9))).isoformat(),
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
