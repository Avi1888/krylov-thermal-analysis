"""Small bridge from predicted thermal categories to illustrative FVM inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .grid_and_boundary import ChipParameters, create_chip_grid
from .thermal_integration import ThermalSolverAdapter, workload_states_to_power_schedule
from .thermal_model import run_thermal_simulation


ILLUSTRATIVE_HEAT_LEVELS = {"Low": 0.25, "Medium": 0.60, "High": 1.0}
ILLUSTRATIVE_REFERENCE_POWER_DENSITY_W_M2 = 60_000.0


@dataclass
class SvmFvmRun:
    history_k: np.ndarray
    predicted_categories: tuple[str, ...]
    power_schedule_w_m2: tuple[np.ndarray, ...]
    solver: ThermalSolverAdapter


def run_svm_fvm_simulation(
    predicted_categories: Any,
    *,
    method: str = "pcg",
    rows: int = 31,
    cols: int = 31,
    steps: int | None = None,
    reference_power_density_w_m2: float = ILLUSTRATIVE_REFERENCE_POWER_DENSITY_W_M2,
    heat_levels: dict[str, float] | None = None,
) -> SvmFvmRun:
    """Select illustrative uniform heat maps and run the existing FVM solver.

    Category-to-heat mapping is a scenario-selection assumption only. It is
    not calibrated Ryzen power, and measured temperature maps are never passed
    to this function.
    """
    states = tuple(str(state) for state in predicted_categories)
    if not states or any(state not in {"Low", "Medium", "High"} for state in states):
        raise ValueError("predicted_categories must be a non-empty sequence of Low/Medium/High labels.")
    n_steps = len(states) if steps is None else steps
    if isinstance(n_steps, bool) or int(n_steps) != n_steps or n_steps < 1:
        raise ValueError("steps must be a positive integer.")
    if n_steps > len(states):
        raise ValueError("steps cannot exceed the number of predicted categories.")
    states = states[:int(n_steps)]
    schedule = workload_states_to_power_schedule(
        states,
        (rows, cols),
        reference_power_density_w_m2,
        heat_levels=ILLUSTRATIVE_HEAT_LEVELS if heat_levels is None else heat_levels,
    )
    parameters = ChipParameters(
        die_thickness=0.0005,
        dt=1e-4,
        sink_temperature=300.0,
        effective_vertical_h=10_000.0,
    )
    grid = create_chip_grid(
        rows, cols, die_width=0.01, die_height=0.01, initial_temperature=300.0
    )
    solver = ThermalSolverAdapter(
        method=method, warm_start=True,
        reuse_preconditioner=(method.lower() == "pcg"),
        tol=1e-8, max_iter=10_000,
    )
    history = run_thermal_simulation(
        grid, parameters, len(states), solver=solver, power_schedule=schedule
    )
    if not np.all(np.isfinite(history)):
        raise RuntimeError("FVM simulation produced non-finite temperatures.")
    failed_steps = [record.step for record in solver.records if not record.result.converged]
    if failed_steps:
        raise RuntimeError(f"{method.upper()} did not converge for steps {failed_steps}.")
    return SvmFvmRun(
        history_k=history,
        predicted_categories=states,
        power_schedule_w_m2=tuple(np.asarray(power).copy() for power in schedule),
        solver=solver,
    )
