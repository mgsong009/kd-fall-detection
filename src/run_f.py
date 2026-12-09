"""Run F in an isolated output tree with D/E regression and smoke gates."""

import argparse
import ast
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
from experiments.experiment_f import plan, read, review_reuse, run, validate_config
from preprocessing.kfall import file_hash, load, verify_sources
from run import configure_runtime

R2 = Path(__file__).resolve().parent
ROOT = R2.parent
CONFIG = R2 / "configs/experiment_f.json"
RESULTS = R2 / "results/experiment_f"
SOURCES = [
    "run.py",
    "run_f.py",
    "experiments/experiment_0.py",
    "experiments/experiment_d.py",
    "experiments/experiment_e.py",
    "experiments/experiment_f.py",
    "models/__init__.py",
    "models/base.py",
    "models/cnn4.py",
    "models/tinycnn.py",
    "models/sequence_teachers.py",
    "preprocessing/kfall.py",
    "tests/verify_experiment_0.py",
    "tests/verify_experiment_d.py",
    "tests/verify_experiment_f.py",
]
E_RUN = R2 / "results/experiment_e/full_20261019_210841_KST_1b0c3418"
D_RUN = R2 / "results/experiment_d/full_20261016_105627_KST_25a99a4a"


def regression_gate(config):
    """Check old numerical functions and old builders against their run snapshot."""
    snapshot = E_RUN / "reproducibility/src"
    for name in ("models/cnn4.py", "models/tinycnn.py"):
        if file_hash(R2 / name) != file_hash(snapshot / name):
            raise ValueError("F changed existing CNN builder: " + name)
    old = ast.parse((snapshot / "models/base.py").read_text(encoding="utf-8"))
    new = ast.parse((R2 / "models/base.py").read_text(encoding="utf-8"))
    functions = (
        "_make_hard_loss",
        "_compute_loss",
        "_make_optimizer",
        "_train_epoch",
        "fit",
        "predict",
        "select_threshold",
        "score_predictions",
    )

    def selected(tree):
        """Map each checked function name to its AST dump."""
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in functions
        }

    if selected(old) != selected(new) or len(selected(old)) != len(functions):
        raise ValueError("F changed existing learning or evaluation function")
    import numpy as np

    from models import build_model

    checks = {}
    for fold in range(5):
        seed = config["reproducibility"]["base_seed"] + fold
        model = build_model("tinycnn_f8", config, (50, 6), seed)
        marker = read(E_RUN / "completed" / f"fold{fold}__initial__tinycnn_f8.json")
        saved = E_RUN / marker["directory"] / "initial.weights.h5"
        probe = build_model("tinycnn_f8", config, (50, 6), seed)
        probe.load_weights(saved)
        if not all(np.array_equal(a, b) for a, b in zip(model.get_weights(), probe.get_weights())):
            raise ValueError(f"F changed old f8 initialization in fold {fold}")
        checks[str(fold)] = file_hash(saved)
    from tests.verify_experiment_d import verify as verify_d

    d_proof = verify_d(D_RUN)
    e_proof = read(E_RUN / "verification.json")
    for prior_run, proof in ((D_RUN, d_proof), (E_RUN, e_proof)):
        report = read(prior_run / "run.json")
        if (
            report["status"] != "passed"
            or proof["status"] != "passed"
            or not proof["full_summary_verified"]
        ):
            raise ValueError("F prior experiment verification missing: " + str(prior_run))
    return {
        "status": "passed",
        "old_builders_identical": True,
        "old_fit_and_scoring_ast_identical": True,
        "f8_initial_weights_equal_to_E": checks,
        "D_run": D_RUN.name,
        "E_run": E_RUN.name,
    }


def snapshot(out):
    """Copy the watched sources, config and optional plan into the run folder."""
    target = out / "reproducibility/src"
    for name in SOURCES + ["configs/experiment_f.json"]:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R2 / name, destination)
    if (ROOT / "docs/실험F_순차실행계획.md").exists():  # private plan, optional
        shutil.copy2(
            ROOT / "docs/실험F_순차실행계획.md", out / "reproducibility/실험F_순차실행계획.md"
        )


def main():
    """Dry-run or run F in smoke/full mode; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "smoke", "full"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--folds", nargs="+", type=int)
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
    six_path = (CONFIG.parent / config["student_prepared_dir"]).resolve()
    nine_path = (CONFIG.parent / config["prepared_dir"]).resolve()
    six_data = load(six_path)
    nine_data = load(nine_path, config)
    verify_sources(six_path, ROOT)
    verify_sources(nine_path, ROOT)
    versions = configure_runtime(config)
    gate = regression_gate(config)
    args.folds = args.folds or ([0] if args.smoke else list(range(5)))
    if len(args.folds) != len(set(args.folds)) or not set(args.folds) <= set(range(5)):
        parser.error("Invalid fold list")
    if args.full and set(args.folds) != set(range(5)):
        parser.error("F full requires five folds")
    reuse = review_reuse(config, six_data, nine_data) if not args.smoke else None
    jobs = plan(args.folds, bool(reuse))
    if args.full and (len(jobs) != 50 or sum(j["role"] == "student" for j in jobs) != 25):
        raise ValueError("F full plan size differs")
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
            for path in (six_path, nine_path)
        },
        "regression_gate": gate,
        "reuse_approval": reuse,
        "mode": "smoke" if args.smoke else "full",
        "folds": args.folds,
        "epochs": args.epochs if args.smoke else None,
        "train_windows": args.train_windows if args.smoke else None,
        "validation_windows": args.validation_windows if args.smoke else None,
    }
    if args.dry_run:
        destination = RESULTS / "preflight" / "dry_run.json"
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
            raise ValueError("F full requires verified smoke")
        from tests.verify_experiment_f import verify

        proof = verify(args.smoke_report)
        previous = read(args.smoke_report / "identity.json")
        for key in (
            "config_sha256",
            "versions",
            "python",
            "platform",
            "source_code_hashes",
            "prepared",
            "regression_gate",
        ):
            if identity[key] != previous[key]:
                raise ValueError("F smoke identity differs: " + key)
        if (
            not proof["smoke_only"]
            or proof["teacher_results"] != 4
            or proof["student_results"] != 5
        ):
            raise ValueError("F smoke conditions incomplete")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.resume_dir:
        out = args.resume_dir.resolve()
        if not out.is_relative_to(RESULTS.resolve()) or read(out / "identity.json") != identity:
            raise ValueError("F resume identity differs")
    else:
        stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S_KST_")
        out = (
            args.output_dir.resolve()
            if args.output_dir
            else RESULTS / (identity["mode"] + "_" + stamp + uuid.uuid4().hex[:8])
        )
        if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve():
            raise ValueError("F output outside F results")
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
        report = run(config, six_data, nine_data, out, args, reuse)
        if any(file_hash(R2 / name) != sha for name, sha in sources.items()):
            raise ValueError("F source changed during execution")
    except BaseException as error:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        _write_json(
            out / "run.json",
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "experiment": "F",
                "smoke_only": args.smoke,
                "test_data_used": not args.smoke,
                "error": repr(error),
            },
        )
        raise
    finally:
        lock.unlink()
    print(
        json.dumps(
            {
                "status": report["status"],
                "teacher_results": report["teacher_results"],
                "student_results": report["student_results"],
                "output_dir": str(out),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
