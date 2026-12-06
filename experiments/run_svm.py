"""Train an SVC for relative measured Ryzen thermal-map categories.

Because every stored 100-frame window overlaps its neighbors by 99 frames,
the 100-sample dataset cannot support a leakage-free chronological holdout.
This command reports that limitation and saves explicitly in-sample diagnostics
for the full-data model used by the illustrative SVM-to-FVM integration.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.svm_thermal_classifier import (
    THERMAL_CLASSES,
    apply_thermal_thresholds,
    build_svc_pipeline,
    classification_metrics,
    extract_window_features,
    load_svm_dataset,
    make_thermal_categories,
    purged_chronological_split,
    thermal_map_mean_targets,
    thermal_thresholds,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text("", encoding="utf-8")


def _portable_path(path: Path) -> str:
    """Store repository-local paths relatively so saved configs travel cleanly."""
    resolved = path.resolve()
    root = Path(__file__).resolve().parents[1]
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def _save_figures(actual, predicted, metrics, output: Path) -> None:
    from sklearn.metrics import confusion_matrix

    output.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(actual, predicted, labels=list(THERMAL_CLASSES))
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(3), xticklabels=THERMAL_CLASSES,
           yticks=range(3), yticklabels=THERMAL_CLASSES,
           xlabel="Predicted category", ylabel="Measured-map category",
           title="SVC training-fit confusion matrix\n(in-sample; not held-out evaluation)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Sample count")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix_in_sample.png", dpi=170)
    plt.close(fig)

    names = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(names, [metrics[name] for name in names], color="#4472C4")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Training-fit SVC metrics (resubstitution only)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "classification_metrics_in_sample.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = [int(np.count_nonzero(actual == label)) for label in THERMAL_CLASSES]
    ax.bar(THERMAL_CLASSES, counts, color=("#70AD47", "#FFC000", "#C00000"))
    ax.set(xlabel="Relative category from measured map means", ylabel="Samples",
           title="Measured-map thermal-category distribution")
    fig.tight_layout()
    fig.savefig(output / "thermal_category_distribution.png", dpi=170)
    plt.close(fig)

    encoding = {label: index for index, label in enumerate(THERMAL_CLASSES)}
    x = np.arange(actual.size)
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(x, [encoding[str(v)] for v in actual], "o-", label="Measured-map category", ms=3)
    ax.plot(x, [encoding[str(v)] for v in predicted], "x--", label="SVC prediction", ms=4)
    ax.set(yticks=range(3), yticklabels=THERMAL_CLASSES, xlabel="Stored sample index",
           ylabel="Category", title="Chronological ordering; predictions are in-sample")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "actual_vs_predicted_categories_in_sample.png", dpi=170)
    plt.close(fig)


def run(dataset_path: Path, output_dir: Path, seed: int, gap: int) -> dict:
    if gap < 99:
        raise ValueError(
            "gap must be at least 99 stored windows to prevent shared raw telemetry frames "
            "for the supplied 100-frame stride-one windows."
        )
    dataset = load_svm_dataset(dataset_path)
    features = extract_window_features(dataset["input"])
    categories = make_thermal_categories(dataset["output"])
    model = build_svc_pipeline(seed)

    split_status = "unavailable"
    split_reason = ""
    try:
        train_indices, test_indices = purged_chronological_split(
            len(features), test_fraction=0.2, gap=gap
        )
        # Fit relative category cut points on training targets only, then
        # apply the same thresholds to both train and test target values.
        means = thermal_map_mean_targets(dataset["output"])
        split_thresholds = thermal_thresholds(means[train_indices])
        train_labels = apply_thermal_thresholds(means[train_indices], split_thresholds)
        test_labels = apply_thermal_thresholds(means[test_indices], split_thresholds)
        model.fit(features[train_indices], train_labels)
        test_predictions = model.predict(features[test_indices])
        split_metrics, _, _ = classification_metrics(test_labels, test_predictions)
        split_status = "evaluated"
    except ValueError as exc:
        split_reason = str(exc)
        train_indices = np.array([], dtype=int)
        test_indices = np.array([], dtype=int)
        split_metrics = {}

    # Fit on the complete dataset for the requested scenario-selection demo.
    # These predictions/metrics are resubstitution diagnostics, not validation.
    model.fit(features, categories.labels)
    predictions = model.predict(features).astype(str)
    in_sample_metrics, per_class, matrix = classification_metrics(categories.labels, predictions)

    tables = output_dir / "tables"
    figures = output_dir / "figures"
    _write_csv(tables / "thermal_category_labels.csv", [
        {"sample_index": i, "mean_measured_map_temperature_c": float(mean),
         "thermal_category": str(label)}
        for i, (mean, label) in enumerate(zip(categories.target_means_c, categories.labels))
    ])
    _write_csv(tables / "svm_predictions.csv", [
        {"sample_index": i, "actual_category_from_measured_map": str(actual),
         "predicted_category": str(predicted), "prediction_scope": "in_sample_resubstitution"}
        for i, (actual, predicted) in enumerate(zip(categories.labels, predictions))
    ])
    _write_csv(tables / "classification_metrics.csv", [
        {"scope": "in_sample_resubstitution_not_generalization", **in_sample_metrics},
        {"scope": "chronological_purged_test", "accuracy": split_metrics.get("accuracy"),
         "precision_macro": split_metrics.get("precision_macro"),
         "recall_macro": split_metrics.get("recall_macro"), "f1_macro": split_metrics.get("f1_macro")},
    ])
    _write_csv(tables / "per_class_training_fit_report.csv", [
        {"class": label, **per_class[label], "sample_count": int(np.count_nonzero(categories.labels == label))}
        for label in THERMAL_CLASSES
    ])
    _write_csv(tables / "training_fit_confusion_matrix.csv", [
        {"actual_class": label, **{f"predicted_{pred}": int(matrix[i, j])
                                    for j, pred in enumerate(THERMAL_CLASSES)}}
        for i, label in enumerate(THERMAL_CLASSES)
    ])
    _save_figures(categories.labels, predictions, in_sample_metrics, figures)
    joblib.dump(model, output_dir / "svc_pipeline.joblib")

    counts = {label: int(np.count_nonzero(categories.labels == label)) for label in THERMAL_CLASSES}
    config = {
        "dataset": _portable_path(dataset_path),
        "input_shape": list(dataset["input"].shape),
        "output_shape": list(dataset["output"].shape),
        "sample_count": int(len(features)),
        "feature_count": int(features.shape[1]),
        "feature_definition": "per-channel temporal mean followed by population standard deviation",
        "feature_names_and_units": "unavailable; channels retained as anonymous numeric columns",
        "nonfinite_policy": "convert to NaN; fit median imputer inside SVC pipeline",
        "target": "mean measured thermal-map temperature in Celsius, categorized by empirical tertiles",
        "thresholds_c": list(categories.thresholds_c),
        "class_counts": counts,
        "seed": int(seed),
        "model": "StandardScaler + RBF SVC, class_weight=balanced",
        "requested_test_fraction": 0.2,
        "purged_window_gap": int(gap),
        "chronological_holdout_status": split_status,
        "chronological_holdout_reason": split_reason,
        "train_samples": int(len(train_indices)),
        "test_samples": int(len(test_indices)),
        "full_data_fit_samples": int(len(features)),
        "in_sample_diagnostics_are_generalization_metrics": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "configuration_and_validation.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"Dataset shapes: input={dataset['input'].shape}, output={dataset['output'].shape}")
    print(f"Feature matrix: {features.shape}; categories: {counts}; thresholds °C={categories.thresholds_c}")
    print(f"Chronological purged holdout: {split_status}; {split_reason or 'scores saved'}")
    print(f"Full-data SVC fit for in-sample scenario-selection demo: {in_sample_metrics}")
    print(f"Results written to {output_dir.resolve()}")
    return config


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data/raw/CPU_R7_4800U.pkl")
    parser.add_argument("--output-dir", type=Path, default=root / "results/real_dataset_svm")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gap", type=int, default=99,
                        help="Purged stored windows; 99 is needed to avoid shared telemetry frames.")
    args = parser.parse_args(argv)
    if args.gap < 99:
        parser.error("--gap must be at least 99 to prevent shared telemetry frames")
    run(args.dataset, args.output_dir, args.seed, args.gap)


if __name__ == "__main__":
    main()
