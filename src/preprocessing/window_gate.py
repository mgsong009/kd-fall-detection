"""Experiment G's six-axis, raw-window gate and whole-trial evaluation."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from models.base import _rates
from preprocessing.kfall import WindowData

PERCENTILES = (50, 75, 90, 95, 97.5, 99)


def axis_statistics(dataset, indices, columns, batch_size=4096):
    """Three acceleration ranges followed by three peak absolute gyro values."""
    if len(columns) != 6:
        raise ValueError("The gate requires exactly six raw axes")
    result = np.empty((len(indices), 6), dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        raw = np.asarray(
            dataset.windows[indices[start : start + batch_size]][:, :, columns], dtype=np.float64
        )
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite raw gate input")
        result[start : start + len(raw), :3] = np.ptp(raw[:, :, :3], axis=1)
        result[start : start + len(raw), 3:] = np.max(np.abs(raw[:, :, 3:]), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite gate statistic")
    return result


def pass_mask(statistics, thresholds):
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if statistics.ndim != 2 or statistics.shape[1] != 6 or thresholds.shape != (6,):
        raise ValueError("Gate dimensions differ")
    if not np.isfinite(statistics).all() or not np.isfinite(thresholds).all():
        raise ValueError("Nonfinite gate value")
    return np.any(statistics > thresholds, axis=1)


def _trial_recall(mask, trial_ids, trial_truth, positive):
    positive_trials = np.unique(trial_ids[trial_truth == positive])
    if not len(positive_trials):
        raise ValueError("Inner validation has no fall trials")
    survived = np.unique(trial_ids[mask & (trial_truth == positive)])
    return float(np.isin(positive_trials, survived).mean())


def fit_gate(train_view, percentiles=PERCENTILES, target=0.99):
    """Select one percentile using only outer-training subjects."""
    if train_view.part != "train" or tuple(train_view.features) != (
        "AccX",
        "AccY",
        "AccZ",
        "GyrX",
        "GyrY",
        "GyrZ",
    ):
        raise ValueError("Gate fitting requires raw six-axis outer train view")
    ds, indices = train_view.dataset, train_view.indices
    stats = axis_statistics(ds, indices, train_view.columns)
    groups = ds.index["subject"][indices]
    trial_ids = train_view.trial_ids
    truth = train_view.trial_truth
    positive = ds.classes.index(train_view.positive_class)
    folds = list(GroupKFold(3).split(indices, groups=groups))
    candidates = []
    for p in percentiles:
        passed, recalls, adl_rates = [], [], []
        for inner_train, inner_val in folds:
            adl_train = truth[inner_train] != positive
            adl_val = truth[inner_val] != positive
            if not adl_train.any() or not adl_val.any():
                raise ValueError("Inner fold has no ADL windows")
            thresholds = np.percentile(stats[inner_train][adl_train], p, axis=0)
            mask = pass_mask(stats[inner_val], thresholds)
            passed.append(mask)
            recalls.append(_trial_recall(mask, trial_ids[inner_val], truth[inner_val], positive))
            adl_rates.append(float(mask[adl_val].mean()))
        # Aggregate original validation trials/windows across the three disjoint folds.
        val_indices = np.concatenate([val for _, val in folds])
        val_mask = np.concatenate(passed)
        recall = _trial_recall(val_mask, trial_ids[val_indices], truth[val_indices], positive)
        adl_rate = float(val_mask[truth[val_indices] != positive].mean())
        candidates.append(
            {
                "percentile": float(p),
                "fall_trial_recall": recall,
                "adl_window_pass_rate": adl_rate,
                "inner_fold_recalls": recalls,
                "inner_fold_adl_rates": adl_rates,
            }
        )
    eligible = [c for c in candidates if c["fall_trial_recall"] >= target]
    if eligible:
        chosen = min(eligible, key=lambda c: (c["adl_window_pass_rate"], -c["percentile"]))
    else:
        chosen = max(
            candidates,
            key=lambda c: (c["fall_trial_recall"], -c["adl_window_pass_rate"], c["percentile"]),
        )
    thresholds = np.percentile(stats[truth != positive], chosen["percentile"], axis=0)
    return {
        "percentile": chosen["percentile"],
        "thresholds": thresholds.tolist(),
        "target_met": bool(eligible),
        "target": target,
        "candidates": candidates,
        "training_subjects": sorted(set(groups.tolist())),
        "training_windows": len(indices),
    }, stats


def filtered_view(original, mask):
    if len(mask) != len(original) or not np.asarray(mask).dtype == np.bool_:
        raise ValueError("Gate mask does not align with original view")
    selected = original.indices[mask]
    return WindowData(
        original.dataset,
        selected,
        original.fold,
        original.features,
        original.normalization_source,
        original.part,
        original.subset,
    )


def whole_trial_scores(original, mask, predictions, thresholds):
    """Score every original trial/window; a rejected window is predicted ADL."""
    mask = np.asarray(mask, dtype=bool)
    if len(mask) != len(original) or not np.array_equal(original.ids[mask], predictions.window_ids):
        raise ValueError("Gated predictions do not align with original windows")
    positive = original.class_order.index(original.positive_class)
    if predictions.class_order != original.class_order or predictions.part != original.part:
        raise ValueError("Prediction class or part differs")
    probs = np.full(len(original), -np.inf, dtype=np.float64)
    probs[mask] = predictions.probabilities[:, positive]
    ids, inverse = np.unique(original.trial_ids, return_inverse=True)
    trial_truth = np.empty(len(ids), dtype=original.trial_truth.dtype)
    for i in range(len(ids)):
        values = np.unique(original.trial_truth[inverse == i])
        if len(values) != 1:
            raise ValueError("Conflicting truth within a trial")
        trial_truth[i] = values[0]
    trial_max = np.full(len(ids), -np.inf)
    np.maximum.at(trial_max, inverse, probs)
    scores = {}
    for name, threshold in thresholds.items():
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid probability threshold")
        window_rates = _rates(original.labels, probs > threshold, positive)
        trial_rates = _rates(trial_truth, trial_max > threshold, positive)
        scores[name] = {
            "threshold": float(threshold),
            "trial_sens": trial_rates["sens"],
            "trial_spec": trial_rates["spec"],
            "trial_gmean": trial_rates["gmean"],
            "win_sens": window_rates["sens"],
            "win_spec": window_rates["spec"],
        }
    return scores


def select_gated_threshold(original, mask, predictions, candidates):
    if original.part != "validation" or predictions.part != "validation":
        raise ValueError("Gated threshold selection requires validation")
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Invalid threshold candidates")
    table = [
        {
            "threshold": float(t),
            **whole_trial_scores(original, mask, predictions, {"candidate": t})["candidate"],
        }
        for t in sorted(candidates)
    ]
    best = max(table, key=lambda row: (row["trial_gmean"], -row["threshold"]))
    return best["threshold"], table


def save_gate_part(path, original, statistics, thresholds, mask):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(
        path,
        window_id=original.ids,
        trial_id=original.trial_ids,
        label=original.labels,
        trial_truth=original.trial_truth,
        statistics=statistics,
        thresholds=np.asarray(thresholds),
        pass_mask=mask,
        metadata=json.dumps(
            {
                "fold": original.fold,
                "part": original.part,
                "dataset_id": original.dataset_id,
                "split_id": original.split_id,
            }
        ),
    )
