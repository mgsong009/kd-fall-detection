"""Independent B raw features, six-axis compatibility, and training-only statistics audit."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R2))
from preprocessing.kfall import file_hash, load
from run import load_config


def verify():
    c = load_config(R2 / "configs/experiment_b.json")
    d = load((R2 / "configs" / c["prepared_dir"]).resolve(), c)
    pre = R2 / "results/verification/experiment_b_preflight"
    module_spec = importlib.util.spec_from_file_location(
        "before_b_kfall", pre / "before_sources/preprocessing/kfall.py"
    )
    original = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(original)
    old = original.load(
        R2 / "results/preprocessing/kfall", load_config(R2 / "configs/experiment_0.json")
    )
    assert d.windows.shape == (310512, 50, 9)
    assert d.splits == old.splits and d.classes == old.classes
    for name in old.index:
        np.testing.assert_array_equal(d.index[name], old.index[name])
    np.testing.assert_array_equal(d.trial_truth, old.trial_truth)
    for start in range(0, len(d.windows), 512):
        np.testing.assert_array_equal(
            d.windows[start : start + 512, :, :6], old.windows[start : start + 512]
        )
    audit = json.loads((d.directory / "source_audit.json").read_text(encoding="utf-8"))
    trials = pd.read_csv(d.directory / "trials.csv")
    rows_verified = 0
    for tid, row in enumerate(trials.itertuples()):
        raw = pd.read_csv(R2.parent / c["datasets"]["kfall"]["sensor_path"] / row.relative_path)
        angles = raw[["EulerX", "EulerY"]].to_numpy(dtype=np.float64)
        rad = np.deg2rad(angles[:, 0])
        expected = np.stack([np.sin(rad), np.cos(rad), angles[:, 1] / 90], axis=-1).astype(
            np.float32
        )
        ids = np.flatnonzero(d.index["trial_index"] == tid)
        for begin in range(0, len(ids), 512):
            selected = ids[begin : begin + 512]
            starts = d.index["start_row"][selected]
            truth = expected[starts[:, None] + np.arange(50)[None, :]]
            np.testing.assert_allclose(d.windows[selected, :, 6:], truth, rtol=0, atol=2e-7)
        rows_verified += len(ids)
        if (tid + 1) % 1000 == 0:
            print("Independent Euler verification", tid + 1, len(trials), flush=True)
    checks = []
    for fold in d.folds:
        train = next(f for f in d.splits["folds"] if f["fold"] == fold)["subjects"]["train"]
        ids = np.flatnonzero(np.isin(d.index["subject"], train))
        total = np.zeros(9)
        squares = np.zeros(9)
        n = 0
        for start in range(0, len(ids), 512):
            x = d.windows[ids[start : start + 512]].astype(np.float64).reshape(-1, 9)
            n += len(x)
            total += x.sum(axis=0)
            squares += (x * x).sum(axis=0)
        mean = total / n
        std = np.sqrt(np.maximum(0, squares / n - mean**2))
        scale = np.where(std < 1e-8, 1, std)
        nine = d.fit_normalization(fold, d.features)
        six = d.fit_normalization(fold, d.features[:6])
        np.testing.assert_allclose(nine["mean"], mean, rtol=0, atol=1e-8)
        np.testing.assert_allclose(nine["scale"], scale, rtol=0, atol=1e-8)
        assert nine["normalization_id"] != six["normalization_id"]
        oldstats = old.fit_normalization(fold, old.features)
        np.testing.assert_allclose(six["mean"], oldstats["mean"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(six["scale"], oldstats["scale"], rtol=0, atol=1e-10)
        for part in ["train", "validation", "test"]:
            v = d.view(fold, part, d.features[:6], six)
            ov = old.view(fold, part, old.features, oldstats)
            batches = zip(v.batches(512), ov.batches(512))
            for x, y in batches:
                np.testing.assert_allclose(x["x"], y["x"], rtol=0, atol=1e-5)
        checks.append(
            {
                "fold": fold,
                "statistics_source": "training_windows_only",
                "six_axis_batches_equal": True,
            }
        )
    protected = json.loads((pre / "protected_files.json").read_text(encoding="utf-8"))
    assert all(file_hash(R2 / name) == sha for name, sha in protected.items())
    result = {
        "status": "passed",
        "windows": len(d.windows),
        "euler_windows_verified": rows_verified,
        "old_six_axis_values_ids_labels_splits_identical": True,
        "normalization": checks,
        "euler_ranges": {k: v for k, v in audit["sensor_ranges"].items() if k.startswith("Euler")},
        "protected_files": len(protected),
        "legacy_dependencies": False,
    }
    (pre / "data_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    verify()
