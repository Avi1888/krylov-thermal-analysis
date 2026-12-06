"""Run the SVM, measured-map, synthetic numerical, and SVM-FVM experiments.

Existing synthetic numerical outputs are reused when present, unless
``--force-numerical`` is supplied. Reuse/skip decisions are printed clearly.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run_module(root: Path, module: str, label: str, extra: list[str] | None = None) -> None:
    command = [sys.executable, "-m", module, *(extra or [])]
    print(f"\n=== {label} ===", flush=True)
    print("Command:", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=root, check=False)
    if completed.returncode:
        raise RuntimeError(f"Experiment {label!r} failed with exit code {completed.returncode}.")


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data/raw/CPU_R7_4800U.pkl")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force-numerical", action="store_true",
                        help="Re-run existing synthetic numerical experiments and regenerate their outputs.")
    args = parser.parse_args(argv)

    _run_module(root, "experiments.run_svm", "SVM classification", [
        "--dataset", str(args.dataset), "--seed", str(args.seed),
    ])

    measured_expected = [
        root / "results/ryzen_measured/tables/measured_map_statistics.csv",
        root / "results/ryzen_measured/tables/consecutive_map_changes.csv",
    ]
    if args.force_numerical or not all(path.is_file() for path in measured_expected):
        _run_module(root, "experiments.run_ryzen_thermal_analysis", "Measured Ryzen map analysis",
                    ["--dataset", str(args.dataset)])
    else:
        print("\n=== Measured Ryzen map analysis ===\nReusing existing measured-map outputs.", flush=True)

    # Existing Stage 3 outputs are preserved and reused by default. If any
    # expected summary is missing, run that experiment and surface failures.
    numerical = [
        ("experiments.run_solver_comparison", "Synthetic CG vs PCG",
         root / "results/synthetic/tables/cg_pcg_summary.csv"),
        ("experiments.run_reuse_comparison", "Synthetic repeated-solve A-D comparison",
         root / "results/synthetic/tables/four_configuration_summary.csv"),
        ("experiments.run_synthetic_thermal_simulation", "Synthetic Markov thermal simulation",
         root / "results/synthetic/tables/synthetic_thermal_summary.csv"),
    ]
    for module, label, expected in numerical:
        if args.force_numerical or not expected.is_file():
            _run_module(root, module, label, ["--output-dir", "results/synthetic", "--seed", str(args.seed)])
        else:
            print(f"\n=== {label} ===\nReusing existing output: {expected.relative_to(root)}", flush=True)

    _run_module(root, "experiments.run_integration", "SVM-to-FVM illustrative integration", [
        "--dataset", str(args.dataset), "--seed", str(args.seed),
    ])
    print("\nAll requested experiments completed or reused from saved outputs.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
