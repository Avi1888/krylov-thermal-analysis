"""Leakage-conscious SVC utilities for the Ryzen telemetry/map dataset.

Telemetry columns are kept anonymous: the supplied pickle has no feature
manifest. Output-map means are used only to construct supervised relative
thermal categories, never as classifier input features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .ryzen_thermal_analysis import EXPECTED_INPUT_SHAPE, EXPECTED_OUTPUT_SHAPE
from .workload_preprocessing import load_thermal_dataset


THERMAL_CLASSES = ("Low", "Medium", "High")


def load_svm_dataset(
    path: str | Path,
    *,
    expected_input_shape: tuple[int, ...] = EXPECTED_INPUT_SHAPE,
    expected_output_shape: tuple[int, ...] = EXPECTED_OUTPUT_SHAPE,
) -> dict[str, np.ndarray]:
    """Load the known dataset layout while allowing telemetry NaN/Inf values.

    Output maps must be finite because they define targets. Telemetry non-finite
    values are retained and handled by ``extract_window_features`` plus the
    training-fitted median imputer. The generic loader only unpickles trusted
    data; shape and numeric checks are applied here.
    """
    data = load_thermal_dataset(path)
    inputs = np.asarray(data["input"])
    maps = np.asarray(data["output"])
    if inputs.shape != expected_input_shape:
        raise ValueError(f"input shape must be {expected_input_shape}; got {inputs.shape}.")
    if maps.shape != expected_output_shape:
        raise ValueError(f"output shape must be {expected_output_shape}; got {maps.shape}.")
    if not np.issubdtype(inputs.dtype, np.number) or not np.issubdtype(maps.dtype, np.number):
        raise ValueError("input and output arrays must be numeric.")
    if not np.all(np.isfinite(maps)):
        raise ValueError("output contains non-finite measured temperatures.")
    return {"input": inputs, "output": maps}


def extract_window_features(telemetry: Any) -> np.ndarray:
    """Return per-channel mean and population std for each telemetry window.

    Accepts ``(samples, time, channels)`` or already-windowed
    ``(samples, channels)`` arrays. NaN and either infinity are treated as
    missing and become NaN for training-time imputation. Output order is all
    means followed by all standard deviations; channel meanings are unknown.
    """
    values = np.asarray(telemetry, dtype=float)
    if values.ndim not in (2, 3) or any(length == 0 for length in values.shape):
        raise ValueError("telemetry must be a non-empty 2D or 3D numeric array.")
    values = values.copy()
    values[~np.isfinite(values)] = np.nan
    if values.ndim == 2:
        values = values[:, None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        means = np.nanmean(values, axis=1)
        stds = np.nanstd(values, axis=1, ddof=0)
    features = np.concatenate((means, stds), axis=1)
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("telemetry must contain at least one sample and one channel.")
    return features


def thermal_map_mean_targets(thermal_maps_c: Any) -> np.ndarray:
    """Compute one measured-map mean in Celsius per sample, for target use."""
    maps = np.asarray(thermal_maps_c, dtype=float)
    if maps.ndim != 3 or maps.shape[0] == 0 or any(size == 0 for size in maps.shape[1:]):
        raise ValueError("thermal_maps_c must have shape (samples, rows, columns).")
    if not np.all(np.isfinite(maps)):
        raise ValueError("thermal_maps_c must contain only finite values.")
    return maps.mean(axis=(1, 2))


@dataclass(frozen=True)
class ThermalLabels:
    labels: np.ndarray
    thresholds_c: tuple[float, float]
    target_means_c: np.ndarray


def make_thermal_categories(
    thermal_maps_c: Any,
    quantiles: tuple[float, float] = (1 / 3, 2 / 3),
) -> ThermalLabels:
    """Create relative Low/Medium/High classes using mean-map tertiles."""
    means = thermal_map_mean_targets(thermal_maps_c)
    low_q, high_q = quantiles
    if not (0 <= low_q < high_q <= 1):
        raise ValueError("quantiles must satisfy 0 <= low < high <= 1.")
    low, high = thermal_thresholds(means, quantiles)
    labels = apply_thermal_thresholds(means, (low, high))
    return ThermalLabels(labels=labels, thresholds_c=(low, high), target_means_c=means)


def thermal_thresholds(
    target_means_c: Any,
    quantiles: tuple[float, float] = (1 / 3, 2 / 3),
) -> tuple[float, float]:
    """Fit category cut points on an explicitly selected target subset."""
    means = np.asarray(target_means_c, dtype=float)
    if means.ndim != 1 or means.size == 0 or not np.all(np.isfinite(means)):
        raise ValueError("target_means_c must be a non-empty finite vector.")
    low_q, high_q = quantiles
    if not (0 <= low_q < high_q <= 1):
        raise ValueError("quantiles must satisfy 0 <= low < high <= 1.")
    low, high = (float(x) for x in np.quantile(means, [low_q, high_q]))
    if not low < high:
        raise ValueError("thermal-map mean quantiles do not support three distinct categories.")
    return low, high


def apply_thermal_thresholds(target_means_c: Any, thresholds_c: tuple[float, float]) -> np.ndarray:
    """Apply already-fitted target thresholds without inspecting other samples."""
    means = np.asarray(target_means_c, dtype=float)
    if means.ndim != 1 or means.size == 0 or not np.all(np.isfinite(means)):
        raise ValueError("target_means_c must be a non-empty finite vector.")
    low, high = (float(x) for x in thresholds_c)
    if not np.isfinite(low) or not np.isfinite(high) or not low < high:
        raise ValueError("thresholds_c must contain finite increasing values.")
    labels = np.full(means.shape, "High", dtype="U6")
    labels[means <= low] = "Low"
    labels[(means > low) & (means <= high)] = "Medium"
    return labels


def purged_chronological_split(
    n_samples: int,
    *,
    test_fraction: float = 0.2,
    gap: int = 99,
) -> tuple[np.ndarray, np.ndarray]:
    """Split ordered windows, purging ``gap`` intervening samples.

    For this dataset each adjacent window advances by one raw telemetry frame
    and has 100 frames, so a no-shared-frame split requires 99 purged windows.
    The function raises when that leaves no test or training samples.
    """
    if isinstance(n_samples, bool) or int(n_samples) != n_samples or n_samples < 2:
        raise ValueError("n_samples must be an integer of at least two.")
    if not np.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be finite and strictly between zero and one.")
    if isinstance(gap, bool) or int(gap) != gap or gap < 0:
        raise ValueError("gap must be a non-negative integer.")
    test_count = max(1, int(np.ceil(n_samples * test_fraction)))
    boundary = n_samples - test_count
    test_start = boundary + int(gap)
    if boundary < 1 or test_start >= n_samples:
        raise ValueError(
            f"A chronological split with {gap} purged windows is impossible for "
            f"{n_samples} samples at test_fraction={test_fraction:g}; no independent "
            "non-empty train/test sets remain."
        )
    return np.arange(boundary, dtype=int), np.arange(test_start, n_samples, dtype=int)


def build_svc_pipeline(seed: int = 2026) -> Pipeline:
    """Build the single preprocessing/training/prediction pipeline."""
    if isinstance(seed, bool) or int(seed) != seed:
        raise ValueError("seed must be an integer.")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", class_weight="balanced", random_state=int(seed))),
    ])


def classification_metrics(
    actual: Any,
    predicted: Any,
) -> tuple[dict[str, float], dict[str, dict[str, float]], np.ndarray]:
    """Calculate standard multiclass metrics in a fixed class order."""
    y_true = np.asarray(actual).astype(str)
    y_pred = np.asarray(predicted).astype(str)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape or y_true.size == 0:
        raise ValueError("actual and predicted must be non-empty matching vectors.")
    unknown = (set(y_true) | set(y_pred)) - set(THERMAL_CLASSES)
    if unknown:
        raise ValueError(f"Unknown thermal classes: {sorted(unknown)}")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(THERMAL_CLASSES), zero_division=0
    )
    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
    }
    per_class = {
        label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
        for i, label in enumerate(THERMAL_CLASSES)
    }
    return summary, per_class, confusion_matrix(y_true, y_pred, labels=list(THERMAL_CLASSES))
