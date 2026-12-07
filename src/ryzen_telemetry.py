"""Named-channel access and relative-time utilities for the Ryzen pickle.

Channel names and broad groups come from the dataset maintainer's public
``DATASET_NOTES.md``. Units are deliberately represented with explicit
status notes because the pickle has no acquisition manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = ROOT / "data" / "metadata" / "CPU_R7_4800U_channels.json"
EXPECTED_CHANNELS = 158
EXPECTED_WINDOWS = 100
EXPECTED_WINDOW_LENGTH = 100
NOMINAL_SAMPLING_FREQUENCY_HZ = 60.0


def load_channel_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Read and structurally validate the attributed 158-channel manifest."""
    with Path(path).open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    channels = manifest.get("channels") if isinstance(manifest, dict) else None
    if manifest.get("channel_count") != EXPECTED_CHANNELS or not isinstance(channels, list):
        raise ValueError("Manifest must declare exactly 158 channels.")
    if len(channels) != EXPECTED_CHANNELS:
        raise ValueError("Manifest must contain exactly 158 channel records.")
    if [item.get("index") for item in channels] != list(range(EXPECTED_CHANNELS)):
        raise ValueError("Manifest indices must be unique, ordered, and zero-based 0..157.")
    names = [item.get("name") for item in channels]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Every channel must have a nonempty documented name.")
    if len(set(names)) != EXPECTED_CHANNELS:
        raise ValueError("Manifest channel names must be unique.")
    if not manifest.get("manifest_source", {}).get("url"):
        raise ValueError("Manifest source attribution is required.")
    if not manifest.get("unit_sources"):
        raise ValueError("Unit-status notes are required.")
    return manifest


def validate_telemetry(
    telemetry: Any,
    *,
    expected_windows: int | None = EXPECTED_WINDOWS,
    expected_window_length: int | None = EXPECTED_WINDOW_LENGTH,
    expected_channels: int = EXPECTED_CHANNELS,
) -> np.ndarray:
    """Validate finite numeric windows in (samples, frames, channels) order."""
    values = np.asarray(telemetry)
    if values.ndim != 3:
        raise ValueError("Telemetry must have shape (windows, frames, channels).")
    if expected_windows is not None and values.shape[0] != expected_windows:
        raise ValueError(f"Expected {expected_windows} windows; got {values.shape[0]}.")
    if expected_window_length is not None and values.shape[1] != expected_window_length:
        raise ValueError(f"Expected window length {expected_window_length}; got {values.shape[1]}.")
    if values.shape[2] != expected_channels:
        raise ValueError(f"Expected {expected_channels} channels; got {values.shape[2]}.")
    if not np.issubdtype(values.dtype, np.number) or not np.all(np.isfinite(values)):
        raise ValueError("Telemetry must contain only finite numeric values.")
    return values


def extract_ryzen_channels(telemetry: Any, manifest: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Extract telemetry blocks using documented zero-based channel indices.

    Returned arrays retain the source window/frame axes. Power values are
    telemetry covariates only; this function does not produce FVM sources.
    """
    values = validate_telemetry(telemetry)
    metadata = manifest if manifest is not None else load_channel_manifest()
    channels = metadata["channels"]
    if len(channels) != EXPECTED_CHANNELS or [c.get("index") for c in channels] != list(range(EXPECTED_CHANNELS)):
        raise ValueError("A valid ordered 158-channel manifest is required.")
    # Check the key documented anchors before assigning semantic groups.
    expected_anchors = {
        0: "thread0-core-effective-frequency",
        16: "thread0-p-state",
        32: "socket0-package-power",
        33: "core0-power",
        40: "core7-power",
        41: "socket0-temperature",
    }
    for index, name in expected_anchors.items():
        if channels[index].get("name") != name:
            raise ValueError(f"Manifest channel {index} does not match documented name {name!r}.")
    return {
        "effective_frequency": values[:, :, 0:16],
        "p_state": values[:, :, 16:32],
        "package_power": values[:, :, 32],
        "core_power": values[:, :, 33:41],
        "socket_temperature": values[:, :, 41],
        "pmu_counters": values[:, :, 42:158],
    }


def reconstruct_unique_frames(telemetry: Any) -> np.ndarray:
    """Reconstruct the relative frame sequence from stride-one overlapping windows.

    Every following window must share its first ``window_length - 1`` frames
    with the preceding window's tail. The resulting sequence contains
    ``window_length + windows - 1`` frames.
    """
    values = validate_telemetry(telemetry, expected_windows=None, expected_window_length=None)
    windows, length, _ = values.shape
    if length < 1 or windows < 1:
        raise ValueError("Telemetry must contain at least one window and one frame.")
    if windows > 1 and length > 1:
        for index in range(windows - 1):
            if not np.array_equal(values[index, 1:, :], values[index + 1, :-1, :]):
                raise ValueError(f"Windows {index} and {index + 1} do not have the documented stride-one overlap.")
    return np.concatenate((values[0], values[1:, -1, :]), axis=0) if windows > 1 else values[0].copy()


def relative_frame_times(frame_count: int, sampling_frequency_hz: float = NOMINAL_SAMPLING_FREQUENCY_HZ) -> np.ndarray:
    """Return nominal relative seconds from frame zero, never absolute timestamps."""
    if not isinstance(frame_count, (int, np.integer)) or frame_count < 1:
        raise ValueError("frame_count must be a positive integer.")
    if not np.isfinite(sampling_frequency_hz) or sampling_frequency_hz <= 0:
        raise ValueError("sampling_frequency_hz must be finite and positive.")
    return np.arange(frame_count, dtype=float) / float(sampling_frequency_hz)


def channel_unit_status(manifest: dict[str, Any], index: int) -> tuple[str, str]:
    """Return documented unit and qualification for a channel index."""
    if index < 0 or index >= EXPECTED_CHANNELS:
        raise IndexError("channel index must be in 0..157")
    for source in manifest["unit_sources"]:
        lower, upper = source["indices"]
        if lower <= index <= upper:
            unit = source.get("unit")
            return (unit if unit is not None else "not specified", source["status"])
    raise ValueError(f"No unit-status metadata covers channel {index}.")


def summarize_channels(frames: Any, manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Summarize each channel over unique chronological telemetry frames."""
    values = np.asarray(frames)
    if values.ndim != 2 or values.shape[1] != EXPECTED_CHANNELS:
        raise ValueError("frames must have shape (frames, 158).")
    if not np.all(np.isfinite(values)):
        raise ValueError("frames must contain only finite values.")
    metadata = manifest if manifest is not None else load_channel_manifest()
    records: list[dict[str, Any]] = []
    for channel in metadata["channels"]:
        index = int(channel["index"])
        column = values[:, index].astype(float, copy=False)
        unit, status = channel_unit_status(metadata, index)
        records.append({
            "channel_index": index,
            "channel_name": channel["name"],
            "unit": unit,
            "unit_status": status,
            "finite_count": int(column.size),
            "minimum": float(np.min(column)),
            "maximum": float(np.max(column)),
            "mean": float(np.mean(column)),
            "standard_deviation_population": float(np.std(column)),
            "percentile_05": float(np.percentile(column, 5)),
            "median": float(np.percentile(column, 50)),
            "percentile_95": float(np.percentile(column, 95)),
        })
    return records
