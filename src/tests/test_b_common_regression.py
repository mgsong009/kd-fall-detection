"""Plan/reuse safety, numerical loss checks and observational-progress equivalence."""

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
import importlib.util

from preprocessing.kfall import file_hash
from run import configure_runtime, load_config

module_spec = importlib.util.spec_from_file_location(
    "before_b_reader",
    R2 / "results/verification/experiment_b_preflight/before_sources/preprocessing/kfall.py",
)
reader = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(reader)
load = reader.load
from experiments.experiment_0 import _mark
from experiments.experiment_a import completed, make_plan
from models import build_model
from models.base import _compute_loss, _make_hard_loss, _metrics, _select_threshold, fit


def main():
    c = load_config(R2 / "configs/experiment_a.json")
    versions = configure_runtime(c)
    plan = make_plan(c, list(range(5)))
    assert len(plan) == 90 and len({j["job_id"] for j in plan}) == 90
    assert all(not any(ch in j["job_id"].replace("/", "__") for ch in '<>:"|?*') for j in plan)
    assert sum(j["role"] == "student" for j in plan) == 60
    assert sum(j["role"] == "teacher" for j in plan) == 10
    assert sum(j["role"] == "initial" for j in plan) == 20
    for bad in [[0, 0], [5], [], [True]]:
        try:
            make_plan(c, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid folds accepted")
    bad = copy.deepcopy(c)
    bad["experiments"]["definitions"]["A"]["conditions"].append(
        bad["experiments"]["definitions"]["A"]["conditions"][0]
    )
    try:
        make_plan(bad, [0])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate condition accepted")
    student = next(j for j in plan if j["role"] == "student" and j["teacher"] == "cnn4")
    try:
        make_plan(c, [0], {student["job_id"]: {"fake": "source"}})
    except ValueError:
        pass
    else:
        raise AssertionError("Reuse without dependency accepted")
    import keras
    import tensorflow as tf

    for name, p in c["models"].items():
        m = build_model(name, c, (50, 6), 42)
        assert m.count_params() == p["audit_parameters"] and m.output_shape[-1] == 2
        if name == "cnn8":
            assert [
                l.output.shape[1] for l in m.layers if isinstance(l, keras.layers.MaxPooling1D)
            ] == [25, 12, 6, 3]
        del m
        keras.backend.clear_session()
    y = np.array([[1, 0], [0, 1]], np.float32)
    student_p = np.array([[0.8, 0.2], [0.3, 0.7]], np.float32)
    teacher_p = np.array([[0.6, 0.4], [0.1, 0.9]], np.float32)
    total, hard, soft = _compute_loss(
        y, tf.constant(student_p), _make_hard_loss(c["training"]), c["training"], teacher_p
    )
    expected_hard = np.mean(np.sum(-0.25 * y * (1 - student_p) ** 2 * np.log(student_p), axis=1))

    def soften(p):
        v = np.log(np.clip(p, 1e-7, 1)) / 2
        e = np.exp(v - v.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    q, p = soften(teacher_p), soften(student_p)
    expected_soft = np.mean(np.sum(q * np.log(q / p), axis=1))
    np.testing.assert_allclose(
        [float(hard), float(soft), float(total)],
        [expected_hard, expected_soft, 0.5 * expected_hard + 2 * expected_soft],
        rtol=1e-5,
        atol=1e-7,
    )
    # Exactly equal probabilities are negative; one positive window determines a trial.
    score = _metrics(
        np.array([0.5, 0.6, 0.1, 0.2]),
        np.array([1, 1, 0, 0]),
        np.array([0, 0, 1, 1]),
        np.array([1, 1, 0, 0]),
        0.5,
        1,
    )
    assert score["win_sens"] == 0.5 and score["trial_sens"] == 1 and score["trial_spec"] == 1
    threshold, _ = _select_threshold(
        np.array([0.9, 0.1]), np.array([0, 1]), np.array([1, 0]), [0.5, 0.6], 1, source="validation"
    )
    assert threshold == 0.5
    data = load((R2 / "configs" / c["prepared_dir"]).resolve(), c)
    channels = c["datasets"]["kfall"]["feature_sets"]["six_axis"]
    stats = data.fit_normalization(0, channels)
    train = data.view(0, "train", channels, stats, count=64, balanced_only=True)
    val = data.view(0, "validation", channels, stats, count=64, balanced_only=True)
    with tempfile.TemporaryDirectory(dir=R2 / "results/verification") as temporary:
        out = Path(temporary)
        initial = out / "initial.weights.h5"
        m = build_model("tinycnn_f2", c, train.shape, 42)
        m.save_weights(initial)
        training = copy.deepcopy(c["training"])
        training["max_epochs"] = 2
        events = []
        a = fit(m, train, val, training, out / "a", initial_weights=initial, seed=42)
        n = build_model("tinycnn_f2", c, train.shape, 42)
        b = fit(
            n,
            train,
            val,
            training,
            out / "b",
            initial_weights=initial,
            seed=42,
            progress=events.append,
        )
        for x, z in zip(m.get_weights(), n.get_weights()):
            np.testing.assert_array_equal(x, z)
        for x, z in zip(a.history["history"], b.history["history"]):
            for k in ["epoch", "loss", "hard", "soft", "validation_loss"]:
                assert x[k] == z[k]
        assert (
            any(e["phase"] == "training" for e in events)
            and sum(e["phase"] == "epoch_end" for e in events) == 2
        )
        root = out / "fixture"
        root.mkdir()
        (root / "completed").mkdir()
        folder = root / "initial"
        folder.mkdir()
        shutil_job = next(j for j in plan if j["role"] == "initial")
        (folder / "initial.weights.h5").write_bytes(initial.read_bytes())
        assert completed(root, shutil_job, True) is None
        _mark(root, shutil_job, folder, {})
        assert completed(root, shutil_job, True) is not None
        (folder / "initial.weights.h5").write_bytes(b"tampered")
        try:
            completed(root, shutil_job, True)
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered completion accepted")
    report = {
        "status": "passed",
        "versions": versions,
        "plan_jobs": 90,
        "numerical_loss_verified": True,
        "progress_does_not_change_training": True,
        "tamper_rejected": True,
        "test_data_used": False,
    }
    target = R2 / "results/verification/experiment_b_preflight/common_regression.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
