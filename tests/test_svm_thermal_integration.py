"""Tests for anonymous telemetry SVC and illustrative FVM integration."""

import pickle
import numpy as np
import pytest

from src.svm_fvm_integration import run_svm_fvm_simulation
from src.svm_thermal_classifier import (
    THERMAL_CLASSES,
    build_svc_pipeline,
    classification_metrics,
    extract_window_features,
    load_svm_dataset,
    make_thermal_categories,
    purged_chronological_split,
)


def test_window_features_are_means_then_population_standard_deviations():
    telemetry = np.array([
        [[1.0, 10.0], [3.0, 14.0]],
        [[5.0, 20.0], [9.0, 24.0]],
    ])
    features = extract_window_features(telemetry)
    np.testing.assert_allclose(features, [[2, 12, 1, 2], [7, 22, 2, 2]])


def test_feature_extraction_marks_nonfinite_values_for_pipeline_imputation():
    telemetry = np.array([
        [[1.0, np.nan], [3.0, np.inf]],
        [[5.0, 7.0], [7.0, 9.0]],
        [[9.0, 11.0], [11.0, 13.0]],
    ])
    features = extract_window_features(telemetry)
    assert np.isnan(features[0, 1:4]).any()
    model = build_svc_pipeline().fit(features, np.array(["Low", "Medium", "High"]))
    assert model.predict(features).shape == (3,)


def test_svm_dataset_loader_allows_nonfinite_telemetry_but_requires_finite_maps(tmp_path):
    payload = {
        "input": np.array([[[1.0, np.nan], [np.inf, 3.0]], [[4.0, 5.0], [6.0, 7.0]]]),
        "output": np.ones((2, 2, 3), dtype=float) * 45.0,
    }
    path = tmp_path / "small.pkl"
    with path.open("wb") as stream:
        pickle.dump(payload, stream)
    loaded = load_svm_dataset(
        path, expected_input_shape=payload["input"].shape,
        expected_output_shape=payload["output"].shape,
    )
    assert loaded["input"].shape == (2, 2, 2)
    assert np.isfinite(loaded["output"]).all()
    assert not np.isfinite(loaded["input"]).all()

    payload["output"][0, 0, 0] = np.nan
    with path.open("wb") as stream:
        pickle.dump(payload, stream)
    with pytest.raises(ValueError, match="non-finite measured temperatures"):
        load_svm_dataset(
            path, expected_input_shape=payload["input"].shape,
            expected_output_shape=payload["output"].shape,
        )


def test_feature_extraction_accepts_sample_channel_array():
    features = extract_window_features(np.array([[1, 2], [3, 4]], dtype=float))
    np.testing.assert_allclose(features, [[1, 2, 0, 0], [3, 4, 0, 0]])


def test_thermal_categories_use_only_map_mean_quantiles():
    maps = np.arange(12, dtype=float).reshape(4, 1, 3)
    categories = make_thermal_categories(maps)
    assert categories.labels.shape == (4,)
    assert set(categories.labels) == set(THERMAL_CLASSES)
    assert categories.thresholds_c[0] < categories.thresholds_c[1]
    np.testing.assert_allclose(categories.target_means_c, maps.mean(axis=(1, 2)))


def test_thermal_categories_reject_unsupported_three_class_distribution():
    maps = np.ones((5, 2, 2)) * 40
    with pytest.raises(ValueError, match="three distinct categories"):
        make_thermal_categories(maps)


def test_chronological_split_purges_overlapping_windows():
    train, test = purged_chronological_split(600, test_fraction=0.2, gap=99)
    assert train[-1] == 479
    assert test[0] == 579
    assert test[0] - train[-1] == 100
    assert train.max() < test.min()


def test_actual_ryzen_sized_dataset_cannot_have_gap_purged_holdout():
    with pytest.raises(ValueError, match="impossible for 100 samples"):
        purged_chronological_split(100, test_fraction=0.2, gap=99)


def test_svc_pipeline_trains_and_predicts_three_classes_with_missing_data():
    features = np.array([
        [0.0, np.nan], [0.1, 0.2], [1.0, 1.1], [1.2, 1.3],
        [2.0, 2.1], [2.2, 2.3],
    ])
    labels = np.array(["Low", "Low", "Medium", "Medium", "High", "High"])
    model = build_svc_pipeline(seed=7).fit(features, labels)
    predictions = model.predict(features)
    assert predictions.shape == labels.shape
    metrics, per_class, matrix = classification_metrics(labels, predictions)
    assert 0 <= metrics["accuracy"] <= 1
    assert set(per_class) == set(THERMAL_CLASSES)
    assert matrix.shape == (3, 3)
    assert matrix.sum() == len(labels)


@pytest.mark.parametrize("method", ["cg", "pcg"])
def test_svm_category_to_fvm_end_to_end_uses_existing_krylov_solver(method):
    categories = ["Low", "Medium", "High"]
    result = run_svm_fvm_simulation(categories, method=method, rows=5, cols=6)
    assert result.history_k.shape == (4, 5, 6)
    assert np.isfinite(result.history_k).all()
    assert result.predicted_categories == tuple(categories)
    assert [float(power.mean()) for power in result.power_schedule_w_m2] == [
        15_000.0, 36_000.0, 60_000.0
    ]
    assert result.solver.method == method
    assert len(result.solver.records) == 3
    assert all(record.result.converged for record in result.solver.records)
