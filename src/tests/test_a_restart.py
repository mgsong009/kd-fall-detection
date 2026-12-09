"""Inject a genuine interrupted fit, then verify initial-state restart and completed-file reuse."""

import copy
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
import experiments.experiment_a as a
from preprocessing.kfall import file_hash, load
from run import configure_runtime, load_config


def snapshot(out):
    result = {}
    for marker in (out / "completed").glob("*.json"):
        record = json.loads(marker.read_text(encoding="utf-8"))
        for name in record["files"]:
            p = out / name
            result[name] = (file_hash(p), p.stat().st_mtime_ns)
    return result


def main():
    config = load_config(R2 / "configs/experiment_a.json")
    configure_runtime(config)
    dataset = load((R2 / "configs" / config["prepared_dir"]).resolve(), config)
    root = R2 / "results/verification" / ("a_restart_" + uuid.uuid4().hex[:8])
    root.mkdir()
    out = root / "run"
    out.mkdir()
    plan = a.make_plan(config, [0])
    options = SimpleNamespace(
        config=config, smoke=True, epochs=2, train_windows=64, validation_windows=64
    )
    original = a.Progress

    class InterruptedProgress(original):
        interrupted = False

        def update(self, values, force=False):
            if (
                not self.interrupted
                and values.get("phase") == "epoch_end"
                and self.state.get("job_id") == "fold0/student/tinycnn_f8/alone"
            ):
                self.interrupted = True
                raise KeyboardInterrupt("Deliberate restart test after first student epoch")
            return super().update(values, force)

    a.Progress = InterruptedProgress
    failed = a.run(plan, dataset, out, options)
    assert failed["status"] == "interrupted"
    before = snapshot(out)
    assert len(list((out / "completed").glob("*.json"))) == 3
    a.Progress = original
    passed = a.run(plan, dataset, out, options)
    assert passed["status"] == "passed" and passed["result_rows"] == 12
    for name, value in before.items():
        p = out / name
        assert (file_hash(p), p.stat().st_mtime_ns) == value
    all_before = snapshot(out)
    again = a.run(plan, dataset, out, options)
    assert again["status"] == "passed" and snapshot(out) == all_before
    result = {
        "status": "passed",
        "interruption_injected": True,
        "incomplete_student_restarted_from_shared_initial": True,
        "completed_artifacts_unchanged_on_restart": True,
        "all_artifacts_unchanged_on_completed_resume": True,
        "test_data_used": False,
        "directory": str(root),
    }
    for job in (j for j in plan if j["role"] == "student"):
        record = a.completed(out, job, True)
        initial = next(j for j in plan if j["job_id"] == job["initial_job"])
        init = a.completed(out, initial, True)
        assert record["initial_weights_id"] == file_hash(
            out / init["directory"] / "initial.weights.h5"
        )
    (root / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (R2 / "results/verification/experiment_a_preflight/restart_checks.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
