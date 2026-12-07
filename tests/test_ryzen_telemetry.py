import json

import numpy as np
import pytest

from src.ryzen_telemetry import (
    DEFAULT_MANIFEST_PATH,
    channel_unit_status,
    extract_ryzen_channels,
    load_channel_manifest,
    reconstruct_unique_frames,
    relative_frame_times,
    summarize_channels,
    validate_telemetry,
)
from src.ryzen_thermal_analysis import load_ryzen_dataset
from experiments.run_ryzen_telemetry_analysis import run_analysis


@pytest.fixture(scope="module")
def manifest():
    return load_channel_manifest()


def test_manifest_has_complete_ordered_unique_official_channel_mapping(manifest):
    channels = manifest["channels"]
    assert len(channels) == 158
    assert [item["index"] for item in channels] == list(range(158))
    assert len({item["name"] for item in channels}) == 158
    assert channels[0]["name"] == "thread0-core-effective-frequency"
    assert channels[15]["name"] == "thread15-core-effective-frequency"
    assert channels[16]["name"] == "thread0-p-state"
    assert channels[31]["name"] == "thread15-p-state"
    assert channels[32]["name"] == "socket0-package-power"
    assert channels[33]["name"] == "core0-power"
    assert channels[40]["name"] == "core7-power"
    assert channels[41]["name"] == "socket0-temperature"
    assert channels[42]["name"] == "fp_retired_ser_ops.sse_ctrl_ret"
    assert channels[157]["name"] == "fp_retired_ser_ops.sse_bot_ret"
    source = manifest["manifest_source"]
    assert "sheldonucr/commercial_thermal_map_dataset" in source["url"]
    assert source["last_updated"]
    assert DEFAULT_MANIFEST_PATH.exists()


def test_manifest_metadata_documents_units_without_fabricating(manifest):
    acq = manifest["acquisition_metadata"]
    assert acq["nominal_sampling_frequency_hz"] == 60.0
    assert "nominal" in acq["sampling_frequency_status"].lower()
    assert "offset" in acq["sampling_frequency_status"].lower()
    assert acq["thermal_map_temperature_unit"] == "degree_Celsius"
    assert acq["thermal_camera_spatial_resolution_m_per_pixel"] == 50e-6
    assert "does not establish exact die" in acq["thermal_camera_spatial_resolution_status"]
    assert any("AMD uProf" in source["url"] for source in manifest["unit_sources"] if source.get("url")) or manifest.get("unit_reference", {}).get("url", "").startswith("https://docs.amd.com/")
    assert manifest["unit_reference"]["url"].startswith("https://docs.amd.com/")


def test_units_and_unit_status_cover_each_channel(manifest):
    for index in range(158):
        unit, status = channel_unit_status(manifest, index)
        assert unit and status
    assert channel_unit_status(manifest, 0)[0] == "MHz"
    assert channel_unit_status(manifest, 16)[0] == "not specified"
    assert channel_unit_status(manifest, 32)[0] == "W"
    assert "estimated" in channel_unit_status(manifest, 33)[1]
    assert channel_unit_status(manifest, 41)[0] == "degree_Celsius"
    assert channel_unit_status(manifest, 42)[0] == "not specified"
    with pytest.raises(IndexError):
        channel_unit_status(manifest, 158)


def test_manifest_loader_rejects_incomplete_mapping(tmp_path, manifest):
    broken = json.loads(json.dumps(manifest))
    broken["channels"].pop()
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="158"):
        load_channel_manifest(path)


def test_validate_telemetry_dimensions_and_finiteness():
    arr = np.zeros((100, 100, 158), dtype=np.float32)
    assert validate_telemetry(arr).shape == (100, 100, 158)
    with pytest.raises(ValueError, match="shape"):
        validate_telemetry(np.zeros((100, 158)))
    with pytest.raises(ValueError, match="windows"):
        validate_telemetry(np.zeros((99, 100, 158)))
    with pytest.raises(ValueError, match="window length"):
        validate_telemetry(np.zeros((100, 99, 158)))
    with pytest.raises(ValueError, match="channels"):
        validate_telemetry(np.zeros((100, 100, 157)))
    arr[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_telemetry(arr)


def test_extraction_uses_documented_channel_ranges(manifest):
    telemetry = np.zeros((100, 100, 158), dtype=np.float32)
    telemetry[..., :] = np.arange(158, dtype=np.float32)
    groups = extract_ryzen_channels(telemetry, manifest)
    assert groups["effective_frequency"].shape == (100, 100, 16)
    assert groups["p_state"].shape == (100, 100, 16)
    assert groups["package_power"].shape == (100, 100)
    assert groups["core_power"].shape == (100, 100, 8)
    assert groups["socket_temperature"].shape == (100, 100)
    assert groups["pmu_counters"].shape == (100, 100, 116)
    assert groups["effective_frequency"][0, 0, 15] == 15
    assert groups["p_state"][0, 0, 0] == 16
    assert groups["package_power"][0, 0] == 32
    assert groups["core_power"][0, 0, 7] == 40
    assert groups["socket_temperature"][0, 0] == 41
    assert groups["pmu_counters"][0, 0, 0] == 42


def test_extraction_rejects_manifest_with_wrong_documented_anchor(manifest):
    bad = json.loads(json.dumps(manifest))
    bad["channels"][32]["name"] = "unknown"
    with pytest.raises(ValueError, match="documented name"):
        extract_ryzen_channels(np.zeros((100, 100, 158)), bad)


def test_reconstruct_unique_frames_from_stride_one_overlap():
    unique = np.arange(6 * 158, dtype=float).reshape(6, 158)
    windows = np.stack([unique[0:4], unique[1:5], unique[2:6]])
    result = reconstruct_unique_frames(windows)
    np.testing.assert_array_equal(result, unique)


def test_reconstruct_rejects_nonoverlapping_or_nonfinite_windows():
    values = np.zeros((2, 4, 158))
    values[1, 0, 0] = 1
    with pytest.raises(ValueError, match="overlap"):
        reconstruct_unique_frames(values)
    values[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        reconstruct_unique_frames(values)


def test_relative_time_uses_nominal_rate_and_zero_origin():
    time = relative_frame_times(199, 60.0)
    assert time[0] == 0.0
    assert time[1] == pytest.approx(1 / 60)
    assert time[99] == pytest.approx(99 / 60)
    assert time[198] == pytest.approx(198 / 60)
    with pytest.raises(ValueError):
        relative_frame_times(0)
    with pytest.raises(ValueError):
        relative_frame_times(4, 0)


def test_summarize_channels_preserves_metadata_and_actual_values(manifest):
    frames = np.tile(np.arange(158, dtype=float), (3, 1))
    frames[:, 0] += np.array([0, 1, 2])
    result = summarize_channels(frames, manifest)
    assert len(result) == 158
    assert result[0]["channel_name"] == manifest["channels"][0]["name"]
    assert result[0]["unit"] == "MHz"
    assert result[0]["finite_count"] == 3
    assert result[0]["minimum"] == 0
    assert result[0]["maximum"] == 2
    assert result[0]["mean"] == 1
    assert result[1]["mean"] == 1


def test_repository_dataset_has_documented_shapes_and_199_relative_frames():
    dataset_path = DEFAULT_MANIFEST_PATH.parents[1] / "raw" / "CPU_R7_4800U.pkl"
    data = load_ryzen_dataset(dataset_path)
    assert data["input"].shape == (100, 100, 158)
    assert data["output"].shape == (100, 223, 280)
    named = extract_ryzen_channels(data["input"])
    assert named["pmu_counters"].shape == (100, 100, 116)
    assert reconstruct_unique_frames(data["input"]).shape == (199, 158)


def test_analysis_refuses_to_overwrite_any_existing_results(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_analysis(dataset_path=tmp_path / "missing.pkl", output_dir=output)
    assert marker.read_text(encoding="utf-8") == "preserve"
