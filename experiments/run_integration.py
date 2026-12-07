"""Run the SVC-to-FVM illustrative scenario-selection integration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.svm_fvm_integration import (
    ILLUSTRATIVE_HEAT_LEVELS,
    ILLUSTRATIVE_REFERENCE_POWER_DENSITY_W_M2,
    run_svm_fvm_simulation,
)
from src.svm_thermal_classifier import (
    build_svc_pipeline,
    extract_window_features,
    load_svm_dataset,
    make_thermal_categories,
)
from src.visualization import plot_chip_heatmap, plot_temperature_trends


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _portable_path(path: Path) -> str:
    """Store repository-local paths relatively so saved configs travel cleanly."""
    resolved = path.resolve()
    root = Path(__file__).resolve().parents[1]
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def run(dataset_path: Path, output_dir: Path, method: str = "pcg", seed: int = 2026) -> dict:
    dataset = load_svm_dataset(dataset_path)
    features = extract_window_features(dataset["input"])
    targets = make_thermal_categories(dataset["output"])
    classifier = build_svc_pipeline(seed)
    classifier.fit(features, targets.labels)
    predicted = classifier.predict(features).astype(str)
    result = run_svm_fvm_simulation(predicted, method=method)

    tables = output_dir / "tables"
    figures = output_dir / "figures"
    rows = []
    for index, (label, power, temperature) in enumerate(zip(
        result.predicted_categories,
        result.power_schedule_w_m2,
        result.history_k[1:],
    )):
        diagnostic = result.solver.records[index].result
        rows.append({
            "step": index,
            "telemetry_window_index": index,
            "predicted_category": label,
            "prediction_scope": "in_sample_resubstitution",
            "scenario": "illustrative_uniform_surface_heat_source",
            "mean_heat_source_w_m2": float(power.mean()),
            "simulated_max_temperature_k": float(temperature.max()),
            "simulated_mean_temperature_k": float(temperature.mean()),
            "solver": method.lower(),
            "converged": bool(diagnostic.converged),
            "iterations": int(diagnostic.iterations),
            "final_true_residual": float(diagnostic.final_residual),
        })
    _write_csv(tables / "svm_fvm_integration_results.csv", rows)

    plot_chip_heatmap(
        result.history_k[-1], figures / "svm_selected_illustrative_fvm_temperature.png",
        title="Illustrative FVM output selected by SVC category (not measured Ryzen map)",
        die_width=0.01, die_height=0.01,
    )
    plot_temperature_trends(
        result.history_k, 1e-4, figures / "svm_selected_illustrative_fvm_temperature_trend.png"
    )
    plt.close("all")
    config = {
        "dataset": _portable_path(dataset_path),
        "seed": int(seed),
        "classifier": "median imputation + StandardScaler + RBF SVC(class_weight=balanced)",
        "feature_definition": "per-channel telemetry mean followed by population standard deviation",
        "prediction_scope": "full-data training fit; in-sample and not a generalization evaluation",
        "target_thresholds_c": list(targets.thresholds_c),
        "fvm_solver": method.lower(),
        "solver_steps": len(rows),
        "grid_shape_rows_cols": [31, 31],
        "die_dimensions_m": [0.01, 0.01],
        "initial_temperature_k": 300.0,
        "material": {
            "density_kg_m3": 2330.0,
            "specific_heat_j_kg_k": 700.0,
            "conductivity_w_m_k": 130.0,
        },
        "die_thickness_m": 0.0005,
        "time_step_s": 1e-4,
        "effective_vertical_cooling_w_m2_k": 10_000.0,
        "sink_temperature_k": 300.0,
        "simulation_duration_s": len(rows) * 1e-4,
        "heat_scenario_mapping": {
            "type": "illustrative uniform surface heat density; not Ryzen-calibrated",
            "reference_power_density_w_m2": ILLUSTRATIVE_REFERENCE_POWER_DENSITY_W_M2,
            "relative_levels": ILLUSTRATIVE_HEAT_LEVELS,
            "resulting_levels_w_m2": {key: ILLUSTRATIVE_REFERENCE_POWER_DENSITY_W_M2 * value
                                       for key, value in ILLUSTRATIVE_HEAT_LEVELS.items()},
        },
        "measured_temperature_maps_used_as_heat_source": False,
        "fvm_outputs_are_measured_ryzen_temperatures": False,
        "solver_tolerance": 1e-8,
        "solver_max_iterations": 10_000,
        "warm_start": True,
        "jacobi_preconditioner_reuse": method.lower() == "pcg",
        "converged_solver_steps": sum(row["converged"] for row in rows),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"SVC predicted categories for {len(predicted)} windows; FVM solver={method.upper()}")
    print(f"Converged steps: {config['converged_solver_steps']}/{len(rows)}")
    print("The heat mapping is illustrative; no measured Ryzen map was used as an FVM source.")
    print(f"Results written to {output_dir.resolve()}")
    return config


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data/raw/CPU_R7_4800U.pkl")
    parser.add_argument("--output-dir", type=Path, default=root / "results/svm_fvm_illustrative")
    parser.add_argument("--method", choices=("cg", "pcg"), default="pcg")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    run(args.dataset, args.output_dir, args.method, args.seed)


if __name__ == "__main__":
    main()
