"""Shared numerical learning and evaluation; experiments own conditions and paths."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def parameter_count(profile, shape, classes):
    """Independent architectural arithmetic; actual Keras count is verified later."""
    width, channels = shape
    if profile["family"] in ("lstm", "transformer"):
        # Their parameter counts are checked against the frozen profile value.
        return profile["audit_parameters"]
    filters = profile["filters"]
    bias = int(profile["conv_bias"])
    if profile["family"] == "temporal_cnn":
        total = 0
        previous = channels
        for _ in range(profile["depth"]):
            total += profile["kernel_size"] * previous * filters + bias * filters
            if profile["batchnorm"]["enabled"]:
                total += 4 * filters  # gamma, beta, moving mean and moving variance
            previous = filters
    elif profile["family"] == "sensor_temporal_cnn":
        total = profile["temporal_kernel"] * filters + bias * filters
        total += channels * filters * filters + bias * filters
    else:
        raise ValueError("Unknown model family")
    return total + filters * classes + classes


def _make_hard_loss(training_config):
    """Instantiate the configured Keras hard loss and check its defaults match the spec."""
    import keras

    spec = training_config["hard_loss"]
    loss = getattr(keras.losses, spec["name"])()
    actual = loss.get_config()
    if any(actual.get(key) != value for key, value in spec["expected_defaults"].items()):
        raise ValueError("Installed focal defaults differ from experiment specification")
    return loss


def _compute_loss(y, student, hard_loss, training_config, teacher=None):
    """Return (total, hard, soft) losses; with a teacher, mix hard loss and T^2-scaled KL."""
    import keras
    import tensorflow as tf

    hard = hard_loss(y, student)
    if teacher is None:
        return hard, hard, tf.zeros_like(hard)
    kd = training_config["distillation"]

    def soften(p):
        """Re-temper probabilities as softmax(log(p) / T)."""
        return tf.nn.softmax(
            tf.math.log(tf.clip_by_value(p, kd["probability_clip_min"], 1.0)) / kd["temperature"],
            axis=-1,
        )

    teacher = tf.stop_gradient(tf.convert_to_tensor(teacher, dtype=student.dtype))
    soft = keras.losses.KLDivergence()(soften(teacher), soften(student))
    total = (1 - kd["alpha_soft_weight"]) * hard + kd["alpha_soft_weight"] * kd[
        "temperature"
    ] ** 2 * soft
    return total, hard, soft


@dataclass
class PredictionCache:
    """Validated per-window class probabilities (N, classes) with labels and provenance."""

    window_ids: np.ndarray
    probabilities: np.ndarray
    class_order: list
    dataset_id: str
    split_id: str
    fold: int
    part: str
    subset: dict | None
    model_id: str | None
    features: list
    normalization_id: str
    normalization_source: dict
    positive_class: str
    labels: np.ndarray
    trial_ids: np.ndarray
    trial_truth: np.ndarray

    def __post_init__(self):
        self.window_ids = np.asarray(self.window_ids)
        self.probabilities = np.asarray(self.probabilities)
        self.labels = np.asarray(self.labels)
        self.trial_ids = np.asarray(self.trial_ids)
        self.trial_truth = np.asarray(self.trial_truth)
        if (
            self.window_ids.ndim != 1
            or self.window_ids.dtype.kind not in "SU"
            or not len(self.window_ids)
            or self.probabilities.ndim != 2
            or self.probabilities.shape != (len(self.window_ids), len(self.class_order))
            or len(set(self.class_order)) != len(self.class_order)
            or self.positive_class not in self.class_order
        ):
            raise ValueError("Invalid IDs, class order or probability dimensions")
        if (
            not np.isfinite(self.probabilities).all()
            or np.any(self.probabilities < 0)
            or np.any(self.probabilities > 1)
            or not np.allclose(self.probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid class probabilities")
        for values in [self.labels, self.trial_ids, self.trial_truth]:
            if values.ndim != 1 or len(values) != len(self.window_ids):
                raise ValueError("Prediction annotations do not align with windows")
        if (
            not np.isin(self.labels, np.arange(len(self.class_order))).all()
            or not np.isin(self.trial_truth, np.arange(len(self.class_order))).all()
            or not self.dataset_id
            or not self.split_id
            or not self.normalization_id
            or not self.normalization_source
            or self.part not in ["train", "validation", "test"]
        ):
            raise ValueError("Invalid prediction labels or provenance")
        self._order = np.argsort(self.window_ids, kind="stable")
        ordered = self.window_ids[self._order]
        if np.any(ordered[1:] == ordered[:-1]):
            raise ValueError("Duplicate prediction window IDs")

    @property
    def metadata(self):
        """Provenance fields stored with the arrays when saving."""
        return {
            key: getattr(self, key)
            for key in [
                "class_order",
                "dataset_id",
                "split_id",
                "fold",
                "part",
                "subset",
                "model_id",
                "features",
                "normalization_id",
                "normalization_source",
                "positive_class",
            ]
        }

    def rows(self, ids):
        """Return probability rows for the requested window IDs, in request order."""
        requested = np.asarray(ids)
        if requested.ndim != 1 or requested.dtype.kind not in "SU":
            raise ValueError("Requested window IDs must be strings")
        positions = np.searchsorted(self.window_ids, requested, sorter=self._order)
        if np.any(positions >= len(self.window_ids)):
            raise ValueError("Teacher probability ID missing")
        rows = self._order[positions]
        if not np.array_equal(self.window_ids[rows], requested):
            raise ValueError("Teacher probability ID missing")
        return self.probabilities[rows]

    def save(self, path):
        """Write the cache to a new compressed .npz file; never overwrite."""
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(
            path,
            window_id=self.window_ids,
            probability=self.probabilities,
            labels=self.labels,
            trial_ids=self.trial_ids,
            trial_truth=self.trial_truth,
            metadata=json.dumps(self.metadata, sort_keys=True),
        )

    @classmethod
    def load(cls, path):
        """Read a cache written by save()."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["window_id"],
                data["probability"],
                labels=data["labels"],
                trial_ids=data["trial_ids"],
                trial_truth=data["trial_truth"],
                **json.loads(str(data["metadata"])),
            )


@dataclass
class FitResult:
    """Trained model with its history, timing and saved weight/model paths."""

    model: object
    history: dict
    epochs: int
    best_validation_loss: float
    training_seconds: float
    initial_weights_id: str
    model_path: Path
    checkpoint_path: Path


@dataclass(frozen=True)
class ThresholdDecision:
    """Selected threshold and candidate table; unpacks as (threshold, candidates)."""

    threshold: float
    candidates: list

    def __iter__(self):
        yield self.threshold
        yield self.candidates


def _make_optimizer(training_config):
    import keras

    specification = dict(training_config["optimizer"])
    name = specification.pop("name")
    return getattr(keras.optimizers, name)(**specification)


def _train_epoch(model, data, optimizer, hard_loss, training_config, teacher, seed, progress=None):
    """Run one shuffled epoch of gradient steps; return mean (total, hard, soft) losses."""
    import keras
    import tensorflow as tf

    rng = np.random.Generator(np.random.PCG64(seed))
    order = rng.permutation(len(data))
    sums, count = np.zeros(3), 0
    for batch in data.batches(training_config["batch_size"], order=order):
        y = keras.utils.to_categorical(batch["y"], len(data.class_order))
        target = None if teacher is None else teacher.rows(batch["window_id"])
        with tf.GradientTape() as tape:
            p = model(batch["x"], training=True)
            values = _compute_loss(y, p, hard_loss, training_config, target)
        gradients = tape.gradient(values[0], model.trainable_variables)
        if any(g is None for g in gradients) or not all(
            bool(tf.reduce_all(tf.math.is_finite(g)).numpy()) for g in gradients
        ):
            raise ValueError("Invalid or disconnected gradients")
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        n = len(batch["y"])
        sums += np.asarray([float(v.numpy()) for v in values]) * n
        count += n
        if progress is not None:
            progress({"phase": "training", "samples": count, "total_samples": len(data)})
    if not count or not np.isfinite(sums).all():
        raise ValueError("Empty data or nonfinite learning loss")
    return sums / count


def _validation_loss(model, data, hard_loss, training_config, teacher):
    """Return the sample-weighted mean total loss over the validation data."""
    import keras

    total, count = 0.0, 0
    for batch in data.batches(training_config["batch_size"]):
        y = keras.utils.to_categorical(batch["y"], len(data.class_order))
        target = None if teacher is None else teacher.rows(batch["window_id"])
        values = _compute_loss(
            y, model(batch["x"], training=False), hard_loss, training_config, target
        )
        total += float(values[0].numpy()) * len(batch["y"])
        count += len(batch["y"])
    if not count or not np.isfinite(total):
        raise ValueError("Empty validation or nonfinite validation loss")
    return total / count


def _weights_id(model):
    """Hash the model's current weights (shapes, dtypes, bytes) into a SHA-256 hex ID."""
    import hashlib

    digest = hashlib.sha256()
    for weights in model.get_weights():
        digest.update(str((weights.shape, weights.dtype.str)).encode())
        digest.update(weights.tobytes())
    return digest.hexdigest()


def _check_fit_data(model, train_data, validation_data, teacher):
    """Raise if the train/validation views, model or teacher caches are inconsistent."""
    if train_data.part != "train" or validation_data.part != "validation":
        raise ValueError("Fit requires train and validation parts")
    if (
        train_data.fold != validation_data.fold
        or train_data.dataset_id != validation_data.dataset_id
        or train_data.split_id != validation_data.split_id
    ):
        raise ValueError("Training/validation identity differs")
    if np.intersect1d(train_data.indices, validation_data.indices).size:
        raise ValueError("Training/validation overlap")
    if (
        train_data.shape != validation_data.shape
        or train_data.features != validation_data.features
        or train_data.normalization_id != validation_data.normalization_id
        or train_data.class_order != validation_data.class_order
        or tuple(model.input_shape[1:]) != train_data.shape
        or model.output_shape[-1] != len(train_data.class_order)
        or tuple(model.class_order) != tuple(train_data.class_order)
    ):
        raise ValueError("Model shape or class order differs")
    for view in [train_data, validation_data]:
        if set(view.labels.tolist()) != set(range(len(view.class_order))):
            raise ValueError("Learning requires all classes")
    if teacher is not None:
        if set(teacher) != {"train", "validation"}:
            raise ValueError("KD requires both train and validation caches")
        for part, view in [("train", train_data), ("validation", validation_data)]:
            cache = teacher[part]
            for key in ["dataset_id", "split_id", "fold", "part", "subset", "class_order"]:
                if getattr(cache, key) != getattr(view, key):
                    raise ValueError("Teacher cache identity differs: " + key)
            if not cache.model_id or not np.array_equal(
                np.sort(cache.window_ids), np.sort(view.ids)
            ):
                raise ValueError("Teacher cache model source or window selection differs")
        if teacher["train"].model_id != teacher["validation"].model_id:
            raise ValueError("Train and validation teacher models differ")


def fit(
    model,
    train_data,
    validation_data,
    training_config,
    output_dir,
    initial_weights=None,
    teacher_predictions=None,
    seed=42,
    progress=None,
):
    """Train with early stopping on validation loss, optionally distilling from teacher caches.

    Restores the best checkpoint, writes model.keras and history.json to a new output_dir
    and returns a FitResult.
    """
    from preprocessing.kfall import file_hash

    epochs = training_config["max_epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("Max epochs must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Explicit learning seed must be an integer")
    _check_fit_data(model, train_data, validation_data, teacher_predictions)
    if initial_weights is not None:
        model.load_weights(initial_weights)
    initial_id = file_hash(initial_weights) if initial_weights is not None else _weights_id(model)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint, model_path = out / "best.weights.h5", out / "model.keras"
    optimizer = _make_optimizer(training_config)
    hard_loss = _make_hard_loss(training_config)
    teacher = teacher_predictions or {}
    early = training_config["early_stopping"]
    history, best, stale = [], float("inf"), 0
    start = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        if progress is not None:
            progress(
                {
                    "phase": "epoch_start",
                    "epoch": epoch + 1,
                    "max_epochs": epochs,
                    "samples": 0,
                    "total_samples": len(train_data),
                }
            )
        loss, hard, soft = _train_epoch(
            model,
            train_data,
            optimizer,
            hard_loss,
            training_config,
            teacher.get("train"),
            seed + epoch,
            progress=progress,
        )
        if progress is not None:
            progress({"phase": "validation"})
        validation_loss = _validation_loss(
            model, validation_data, hard_loss, training_config, teacher.get("validation")
        )
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(loss),
                "hard": float(hard),
                "soft": float(soft),
                "validation_loss": validation_loss,
                "seconds": time.perf_counter() - epoch_start,
            }
        )
        if validation_loss < best - early["min_delta"]:
            best, stale = validation_loss, 0
            model.save_weights(checkpoint)
        else:
            stale += 1
        if progress is not None:
            progress(
                {
                    "phase": "epoch_end",
                    "epoch": epoch + 1,
                    "max_epochs": epochs,
                    "loss": float(loss),
                    "validation_loss": validation_loss,
                    "best_validation_loss": best,
                    "stale_epochs": stale,
                    "epoch_seconds": time.perf_counter() - epoch_start,
                }
            )
        if stale >= early["patience"]:
            break
    model.load_weights(checkpoint)
    model.save(model_path)
    seconds = time.perf_counter() - start
    record = {
        "history": history,
        "epochs": len(history),
        "best_validation_loss": best,
        "seconds": seconds,
        "optimizer": training_config["optimizer"],
        "mode": "alone" if teacher_predictions is None else "distilled",
        "initial_weights_id": initial_id,
        "model_path": str(model_path),
        "checkpoint_path": str(checkpoint),
        "seed": seed,
    }
    (out / "history.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf-8"
    )
    return FitResult(model, record, len(history), best, seconds, initial_id, model_path, checkpoint)


def predict(model, data, batch_size):
    """Predict class probabilities for every window in data and return a PredictionCache."""
    if tuple(model.input_shape[1:]) != data.shape or model.output_shape[-1] != len(
        data.class_order
    ):
        raise ValueError("Prediction shape or classes differ")
    probabilities = np.empty((len(data), model.output_shape[-1]), dtype=np.float32)
    offset = 0
    for batch in data.batches(batch_size):
        values = model(batch["x"], training=False).numpy()
        end = offset + len(values)
        if not np.array_equal(batch["window_id"], data.ids[offset:end]):
            raise ValueError("Prediction ID order differs")
        probabilities[offset:end] = values
        offset = end
    if offset != len(data):
        raise ValueError("Prediction incomplete")
    return PredictionCache(
        data.ids,
        probabilities,
        class_order=list(data.class_order),
        dataset_id=data.dataset_id,
        split_id=data.split_id,
        fold=data.fold,
        part=data.part,
        subset=data.subset,
        model_id=None,
        features=list(data.features),
        normalization_id=data.normalization_id,
        normalization_source=data.normalization_source,
        positive_class=data.positive_class,
        labels=data.labels,
        trial_ids=data.trial_ids,
        trial_truth=data.trial_truth,
    )


import math


def _rates(truth, predicted, positive):
    """Return sensitivity, specificity and G-mean of boolean predictions against truth."""
    truth = np.asarray(truth)
    predicted = np.asarray(predicted, dtype=bool)
    actual = truth == positive
    if not actual.any() or actual.all():
        raise ValueError("Both classes are required for sensitivity/specificity")
    sens = float(predicted[actual].mean())
    spec = float((~predicted[~actual]).mean())
    return {"sens": sens, "spec": spec, "gmean": math.sqrt(sens * spec)}


def _trial_aggregation(probabilities, trial_ids, trial_truth):
    """Aggregate window probabilities per trial by max; return (trial IDs, max, truth)."""
    p = np.asarray(probabilities, dtype=np.float64)
    ids = np.asarray(trial_ids)
    truth = np.asarray(trial_truth)
    if p.ndim != 1 or not (len(p) == len(ids) == len(truth)) or not len(p):
        raise ValueError("Invalid or empty prediction arrays")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and within zero to one")
    unique, inverse = np.unique(ids, return_inverse=True)
    maximum = np.full(len(unique), -np.inf)
    np.maximum.at(maximum, inverse, p)
    minimum_truth = np.full(len(unique), np.inf)
    maximum_truth = np.full(len(unique), -np.inf)
    np.minimum.at(minimum_truth, inverse, truth)
    np.maximum.at(maximum_truth, inverse, truth)
    if not np.array_equal(minimum_truth, maximum_truth):
        raise ValueError("Conflicting trial truth within a trial")
    return unique, maximum, minimum_truth.astype(truth.dtype)


def _metrics(probabilities, window_truth, trial_ids, trial_truth, threshold, positive):
    """Window- and trial-level (max probability) rates at one threshold (p > threshold)."""
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    ids, maximum, truth = _trial_aggregation(probabilities, trial_ids, trial_truth)
    if len(window_truth) != len(probabilities):
        raise ValueError("Window truth and prediction count mismatch")
    windows = _rates(window_truth, np.asarray(probabilities) > threshold, positive)
    trials = _rates(truth, maximum > threshold, positive)
    return {
        "threshold": float(threshold),
        "trial_sens": trials["sens"],
        "trial_spec": trials["spec"],
        "trial_gmean": trials["gmean"],
        "win_sens": windows["sens"],
        "win_spec": windows["spec"],
    }


def _select_threshold(probabilities, trial_ids, trial_truth, candidates, positive, *, source):
    """Pick the candidate with the highest trial G-mean (lowest threshold on ties)."""
    if source != "validation":
        raise ValueError("Threshold selection is restricted to validation data")
    if not candidates or any(not 0 <= t <= 1 for t in candidates):
        raise ValueError("Invalid threshold candidates")
    _, maximum, truth = _trial_aggregation(probabilities, trial_ids, trial_truth)
    table = [
        {"threshold": float(t), **_rates(truth, maximum > t, positive)}
        for t in sorted(set(candidates))
    ]
    best = max(table, key=lambda row: (row["gmean"], -row["threshold"]))
    return best["threshold"], table


def select_threshold(validation_predictions, evaluation_config):
    """Select the trial G-mean-optimal threshold from validation predictions."""
    if validation_predictions.part != "validation":
        raise ValueError("Thresholds can only be selected on validation")
    positive = validation_predictions.class_order.index(validation_predictions.positive_class)
    threshold, candidates = _select_threshold(
        validation_predictions.probabilities[:, positive],
        validation_predictions.trial_ids,
        validation_predictions.trial_truth,
        evaluation_config["threshold_candidates"],
        positive,
        source="validation",
    )
    return ThresholdDecision(threshold, candidates)


def score_predictions(predictions, thresholds, positive_class):
    """Score predictions per threshold; a mapping gives a dict, a sequence a list."""
    positive = predictions.class_order.index(positive_class)

    def score(threshold):
        return _metrics(
            predictions.probabilities[:, positive],
            predictions.labels,
            predictions.trial_ids,
            predictions.trial_truth,
            threshold,
            positive,
        )

    if hasattr(thresholds, "items"):
        return {name: score(threshold) for name, threshold in thresholds.items()}
    return [score(threshold) for threshold in thresholds]
