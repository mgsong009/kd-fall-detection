"""Independently recompute G gate coverage, thresholds and whole-trial metrics."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.kfall import file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _gate(path):
    with np.load(path, allow_pickle=False) as data:
        return {
            name: data[name]
            for name in ("window_id", "trial_id", "label", "trial_truth", "pass_mask")
        }


def _probability(path):
    with np.load(path, allow_pickle=False) as data:
        return data["window_id"], data["probability"], read_metadata(data)


def read_metadata(data):
    return json.loads(str(data["metadata"]))


def _score(gate, ids, probabilities, threshold, positive):
    if not np.array_equal(gate["window_id"][gate["pass_mask"]], ids):
        raise ValueError("G verification prediction IDs differ from gate")
    if not np.isfinite(probabilities).all() or probabilities.shape != (len(ids), 2):
        raise ValueError("G verification probability invalid")
    predicted = np.zeros(len(gate["window_id"]), dtype=bool)
    predicted[gate["pass_mask"]] = probabilities[:, positive] > threshold
    label = gate["label"] == positive
    if not label.any() or label.all():
        raise ValueError("G verification window class missing")
    win_sens = float(predicted[label].mean())
    win_spec = float((~predicted[~label]).mean())
    trial_ids, inverse = np.unique(gate["trial_id"], return_inverse=True)
    truth, decisions = [], []
    for index in range(len(trial_ids)):
        rows = inverse == index
        values = np.unique(gate["trial_truth"][rows])
        if len(values) != 1:
            raise ValueError("G verification trial truth conflict")
        truth.append(values[0] == positive)
        decisions.append(bool(predicted[rows].any()))
    truth, decisions = np.asarray(truth), np.asarray(decisions)
    if not truth.any() or truth.all():
        raise ValueError("G verification trial class missing")
    sens = float(decisions[truth].mean())
    spec = float((~decisions[~truth]).mean())
    return {
        "threshold": float(threshold),
        "trial_sens": sens,
        "trial_spec": spec,
        "trial_gmean": math.sqrt(sens * spec),
        "win_sens": win_sens,
        "win_spec": win_spec,
    }


def _same(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)


def verify(run_dir):
    out = Path(run_dir).resolve()
    identity, config, plan, report = (
        read(out / name)
        for name in ("identity.json", "config.json", "execution_plan.json", "run.json")
    )
    if report["status"] != "passed" or report["experiment"] != "G":
        raise ValueError("G run has not passed")
    smoke = report["smoke_only"]
    if report["test_data_used"] == smoke or len(plan) != 14 * len(identity["folds"]):
        raise ValueError("G run mode or plan count differs")
    if not smoke and (
        len(plan) != 70 or report["student_results"] != 45 or report["teacher_results"] != 10
    ):
        raise ValueError("G full count differs")
    snapshot = out / "reproducibility/src"
    for name, sha in identity["source_code_hashes"].items():
        if file_hash(snapshot / name) != sha:
            raise ValueError("G source snapshot changed: " + name)
    if file_hash(snapshot / "configs/experiment_g.json") != identity["config_sha256"]:
        raise ValueError("G config snapshot changed")
    records = {}
    for job in plan:
        marker = out / "completed" / (job["job_id"].replace("/", "__") + ".json")
        record = read(marker)
        if record["job"] != job:
            raise ValueError("G job marker identity changed")
        for name, sha in record["files"].items():
            path = (out / name).resolve()
            if not path.is_relative_to(out) or file_hash(path) != sha:
                raise ValueError("G completed artifact changed: " + name)
        records[job["job_id"]] = record
    checked = 0
    for fold in identity["folds"]:
        gate_dir = out / f"fold_{fold}" / "gate"
        rule = read(gate_dir / "rule.json")
        if not 0 < rule["percentile"] <= 100 or len(rule["thresholds"]) != 6:
            raise ValueError("G gate rule malformed")
        gates = {}
        for part in ("train", "validation") if smoke else ("train", "validation", "test"):
            full = gate_dir / f"{part}.npz"
            gate = _gate(full)
            with np.load(full, allow_pickle=False) as data:
                expected = np.any(data["statistics"] > np.asarray(rule["thresholds"]), axis=1)
                if not np.array_equal(expected, gate["pass_mask"]):
                    raise ValueError("G saved gate mask differs from statistics")
            gates[part] = _gate(gate_dir / f"smoke_{part}.npz") if smoke else gate
        evaluation = "validation" if smoke else "test"
        for job in (j for j in plan if j["fold"] == fold and j["role"] in ("teacher", "student")):
            record = records[job["job_id"]]
            folder = out / record["directory"]
            val_ids, val_prob, val_meta = _probability(folder / "validation_predictions.npz")
            if val_meta["part"] != "validation":
                raise ValueError("G threshold selection source differs")
            positive = val_meta["class_order"].index(config["classes"]["positive"])
            candidates = []
            for t in sorted(config["evaluation"]["threshold_candidates"]):
                score = _score(gates["validation"], val_ids, val_prob, t, positive)
                candidates.append(score)
            selected = max(candidates, key=lambda row: (row["trial_gmean"], -row["threshold"]))[
                "threshold"
            ]
            saved = read(folder / "thresholds.json")
            if saved["source"] != "validation" or not _same(saved["selected"], selected):
                raise ValueError("G selected threshold differs")
            filename = "validation_check_predictions.npz" if smoke else "test_predictions.npz"
            ids, prob, metadata = _probability(folder / filename)
            if metadata["part"] != evaluation:
                raise ValueError("G evaluation part differs")
            row = read(folder / "metrics.json")
            for criterion, threshold in (
                ("fixed", config["evaluation"]["fixed_threshold"]),
                ("selected", selected),
            ):
                score = _score(gates[evaluation], ids, prob, threshold, positive)
                for name, value in score.items():
                    if not _same(row[f"{criterion}_{name}"], value):
                        raise ValueError(f"G metric differs: {job['job_id']} {criterion}_{name}")
            checked += 1
    result = {
        "status": "passed",
        "experiment": "G",
        "smoke_only": smoke,
        "test_data_used": not smoke,
        "jobs_verified": len(records),
        "models_verified": checked,
        "student_results": report["student_results"],
        "teacher_results": report["teacher_results"],
    }
    (out / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir), indent=2))
