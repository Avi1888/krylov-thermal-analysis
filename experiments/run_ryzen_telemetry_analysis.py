"""Summarize named Ryzen telemetry without driving the numerical FVM model.

Run from the repository root with ``python -m experiments.run_ryzen_telemetry_analysis``.
The default results directory is created only if absent; existing outputs are
never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.ryzen_telemetry import (
    DEFAULT_MANIFEST_PATH,
    NOMINAL_SAMPLING_FREQUENCY_HZ,
    extract_ryzen_channels,
    load_channel_manifest,
    relative_frame_times,
    reconstruct_unique_frames,
    summarize_channels,
    validate_telemetry,
)
from src.ryzen_thermal_analysis import load_ryzen_dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = ROOT / "data" / "raw" / "CPU_R7_4800U.pkl"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "ryzen_telemetry"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_figures(frames: np.ndarray, output_dir: Path, fs: float) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = relative_frame_times(len(frames), fs)
    saved: list[str] = []
    # Plot each reconstructed unique frame once, not every repeated value in
    # the overlapping-window tensor.
    powers = np.column_stack((frames[:, 32], frames[:, 33:41]))
    power_names = ["socket0-package-power"] + [f"core{i}-power" for i in range(8)]
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    for index, name in enumerate(power_names):
        ax.plot(time, powers[:, index], linewidth=0.9, label=name)
    ax.set(xlabel="Nominal relative time from first frame (s)", ylabel="uProf-estimated power telemetry (W)",
           title="Ryzen package and core power telemetry")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize="small")
    filename = "package_and_core_power_telemetry.png"
    fig.savefig(output_dir / filename, dpi=160)
    plt.close(fig)
    saved.append(filename)

    frequencies = frames[:, 0:16]
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.plot(time, np.mean(frequencies, axis=1), color="tab:blue", label="Mean across 16 thread channels")
    ax.fill_between(time, np.min(frequencies, axis=1), np.max(frequencies, axis=1),
                    color="tab:blue", alpha=0.18, label="Per-frame channel range")
    ax.set(xlabel="Nominal relative time from first frame (s)", ylabel="Effective frequency telemetry (MHz)",
           title="Ryzen effective-frequency telemetry")
    ax.grid(alpha=0.25)
    ax.legend()
    filename = "effective_frequency_telemetry.png"
    fig.savefig(output_dir / filename, dpi=160)
    plt.close(fig)
    saved.append(filename)

    temperature = frames[:, 41]
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    ax.plot(time, temperature, color="tab:red", linewidth=1)
    ax.set(xlabel="Nominal relative time from first frame (s)", ylabel="Socket temperature telemetry (°C)",
           title="Ryzen socket-temperature telemetry (Tctl reference per AMD uProf guide)")
    ax.grid(alpha=0.25)
    filename = "socket_temperature_telemetry.png"
    fig.savefig(output_dir / filename, dpi=160)
    plt.close(fig)
    saved.append(filename)
    return saved


def run_analysis(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Run summaries from the real pickle and write to a new results folder."""
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")
    dataset = load_ryzen_dataset(dataset_path)
    telemetry = validate_telemetry(dataset["input"])
    manifest = load_channel_manifest(manifest_path)
    channels = extract_ryzen_channels(telemetry, manifest)
    frames = reconstruct_unique_frames(telemetry)
    fs = float(manifest["acquisition_metadata"]["nominal_sampling_frequency_hz"])
    relative_time = relative_frame_times(len(frames), fs)

    out.mkdir(parents=True, exist_ok=False)
    summary_rows = summarize_channels(frames, manifest)
    _write_csv(out / "channel_summary.csv", summary_rows)
    telemetry_rows = []
    channel_names = [record["name"] for record in manifest["channels"]]
    for frame_index, (instant, sample) in enumerate(zip(relative_time, frames)):
        row: dict[str, Any] = {"frame_index_relative": frame_index, "nominal_relative_time_s": instant}
        row.update({name: float(sample[i]) for i, name in enumerate(channel_names)})
        telemetry_rows.append(row)
    _write_csv(out / "unique_telemetry_frames.csv", telemetry_rows)

    # The maintainer's notes/dissertation describe the map paired with each
    # history as corresponding to that history's final telemetry frame.
    pairing = []
    for window_index in range(telemetry.shape[0]):
        endpoint = window_index + telemetry.shape[1] - 1
        pairing.append({
            "map_index": window_index,
            "telemetry_window_index": window_index,
            "window_start_frame_relative": window_index,
            "window_end_frame_relative": endpoint,
            "nominal_relative_time_s": float(relative_time[endpoint]),
            "pairing_basis": "documented window history endpoint; no absolute timestamp in pickle",
        })
    _write_csv(out / "thermal_map_pairing_timeline.csv", pairing)

    figures = _save_figures(frames, out, fs)
    config = {
        "dataset_path": str(Path(dataset_path)),
        "dataset_shapes": {"input": list(telemetry.shape), "output": list(dataset["output"].shape)},
        "channel_manifest_path": str(Path(manifest_path)),
        "manifest_source": manifest["manifest_source"],
        "unique_telemetry_frame_count": int(len(frames)),
        "overlap_verified_exactly": True,
        "window_stride_frames": 1,
        "nominal_sampling_frequency_hz": fs,
        "frequency_status": manifest["acquisition_metadata"]["sampling_frequency_status"],
        "absolute_timestamps_available": False,
        "relative_time_method": "frame_index / nominal_sampling_frequency_hz, starting at zero",
        "map_pairing_status": manifest["acquisition_metadata"]["input_output_pairing_status"],
        "map_pixel_pitch_status": manifest["acquisition_metadata"]["thermal_camera_spatial_resolution_status"],
        "unit_source_notes": manifest["unit_sources"],
        "output_uses_real_dataset_only": True,
        "power_telemetry_used_as_fvm_source": False,
        "measured_temperature_maps_used_as_fvm_source": False,
        "fvm_simulation_run": False,
        "outputs": ["channel_summary.csv", "unique_telemetry_frames.csv",
                    "thermal_map_pairing_timeline.csv", *figures],
        "limitations": [
            "Nominal relative times are not measured absolute timestamps.",
            "The exact acquisition software version/settings and exact sampling interval are not in the pickle.",
            "Telemetry power values are not spatial heat-source maps and are not connected to the FVM.",
            "Thermal-map pixel pitch does not provide exact die registration.",
        ],
    }
    (out / "configuration.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": out, "frame_count": len(frames), "channel_count": len(summary_rows),
            "figure_files": figures, "config": config}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    result = run_analysis(args.dataset, args.output_dir, args.manifest)
    print(f"Analyzed real dataset telemetry: {result['frame_count']} unique frames, {result['channel_count']} channels")
    print(f"Outputs: {result['output_dir']}")
    for name in result["config"]["outputs"]:
        print(f"  {name}")


if __name__ == "__main__":
    main()
