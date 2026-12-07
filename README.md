# Workload-Aware Processor Thermal Simulation

A Python project for a reduced two-dimensional chip thermal model, sparse
Conjugate Gradient (CG) and Jacobi-preconditioned CG (PCG) solvers, workload
state modelling, and repeated-solve experiments. The integrated project keeps
Member 1's thermal discretization and Member 2's solver/workload modules as
separate, documented responsibilities.

## Model and finite-volume formulation (Member 1)

The die is represented by a uniform, cell-centred grid. For die dimensions
`W × H` and `cols × rows` control volumes,
`dx = W/cols`, `dy = H/rows`; cell centres are at
`x_c = (c + 1/2) dx`, `y_r = (r + 1/2) dy`. Temperature and power maps keep
shape `(rows, cols)`, with C-order/row-major flattening for solver vectors.

The reduced thermal model is

```text
rho*cp*dT/dt = k*laplacian(T) - (h_eff/t_die)*(T - T_sink) + p_surface/t_die
```

Backward Euler integrated over a cell of area `Ac = dx*dy` and die thickness
`t_die` gives

```text
(rho*cp*t_die*Ac/dt + h_eff*Ac + sum(Gij))*T_i(new)
    - sum(Gij*T_j(new))
  = rho*cp*t_die*Ac/dt*T_i(old) + h_eff*Ac*T_sink + p_i*Ac
```

Here `Gx = k*t_die*dy/dx` and `Gy = k*t_die*dx/dy`. The four lateral die
edges are insulated: zero normal flux is imposed at boundary faces by omitting
conductances to cells outside the die. The capacity term makes the assembled
matrix symmetric positive definite for finite positive density, heat capacity,
conductivity, thickness and time step, with nonnegative cooling coefficient.
The cooling term models an effective vertical package path. This is a reduced
educational model, not a calibrated full processor/package simulation.

The source interface is surface power density in `W/m^2`. A measured
temperature map is not a heat-source map and must not be passed as one.
Visualization converts internal Kelvin values to Celsius using
`T_C = T_K - 273.15`; physical plot extents span the full die dimensions.
See [README_member1.md](README_member1.md) for Member 1's detailed model
assumptions and validation notes.

## Solvers, workload model, and integration (Member 2)

- `src/krylov_solvers.py` implements CG and Jacobi-PCG, returning solver status,
  residual history, independently verified final true residual and timings.
- `src/preconditioners.py` builds Jacobi preconditioners and checks matrix
  fingerprints before reuse.
- `src/markov_model.py` estimates workload-state transitions and generates
  seeded sequences.
- `src/workload_preprocessing.py` loads and summarizes dataset arrays,
  supports explicit metric selection, categorizes scores and maps states to
  relative intensities. It does not infer undocumented metric meanings.
- `src/repeated_solve.py` runs cold/warm-start and rebuild/reuse configurations
  A–D; a changed matrix causes a preconditioner rebuild.
- `src/thermal_integration.py` adapts the solver callback to the thermal loop
  and converts relative workload intensity to explicit `W/m^2` maps.
- `src/benchmark.py` provides summaries and plotting helpers.

Member 1's `run_thermal_simulation(..., solver=...)` accepts a callback with
signature `(A, b) -> flat_solution`. Use
`ThermalSolverAdapter(method="cg")` or
`ThermalSolverAdapter(method="pcg", warm_start=True,
reuse_preconditioner=True)`. The latter reuses Jacobi only when the matrix is
unchanged. `workload_states_to_power_schedule()` requires a caller-selected
reference power density; it is an illustrative scale unless independently
calibrated.

## Dataset and interpretation limits

`data/raw/CPU_R7_4800U.pkl` is the supplied dataset. Its arrays have input shape
`(100, 100, 158)` and output shape `(100, 223, 280)`. The input metric names
and metric-to-meaning mapping are not embedded in the pickle. The dataset
maintainer's current [input-column and acquisition notes](https://github.com/sheldonucr/commercial_thermal_map_dataset/blob/main/DATASET_NOTES.md)
provide the ordered 158-channel mapping, nominal 60 Hz capture rate, and
50 µm/pixel thermal-image resolution. AMD uProf documentation identifies its
power values as estimated average power in watts; these are telemetry values,
not a spatial die-power map. Adjacent input windows overlap by 99 telemetry
frames, establishing relative stored order across 199 unique frames. The
absolute start time and any residual metric-to-camera timing offset are not
available. Dataset output maps are measured temperatures in Celsius, not
power maps; quantitative comparison with the thermal model still requires a
verified die-domain registration and compatible boundary conditions.
Synthetic workloads and heat intensities are not measured Ryzen 7 4800U
behavior or calibrated processor power.
The dataset source documentation and research paper are available from the
[dataset documentation](https://sheldonucr.github.io/commercial_thermal_map_dataset/)
and [associated paper](https://doi.org/10.1145/3670474.3685963).

To inspect the supplied dataset and produce per-metric descriptive statistics:

```bash
python -m experiments.inspect_dataset
```

The legacy workload-sequence script can be run with an explicitly selected
numeric column. Although the upstream notes identify the channels, this runner
does not resolve the selected index through that manifest or validate the
field's acquisition units. Treat its output as exploratory and do not label it
as a named workload. The measured thermal-map
analysis below does not use telemetry columns. The script still requires
`--assume-chronological-sample-order` as an
explicit acknowledgement of the relative order established by overlapping
windows; that flag does not validate the selected feature's meaning.

```bash
python -m experiments.run_workload_sequence --metric-index INDEX --assume-chronological-sample-order
```

Only load trusted pickle files: Python pickle deserialization can execute code.

## Ryzen 7 4800U Measured Thermal-Map Analysis

The measured-data experiment analyzes the actual `output` array in
`data/raw/CPU_R7_4800U.pkl`. Its input shape is `(100, 100, 158)`: 100
windows, each containing 100 frames and 158 telemetry columns. The output has
100 corresponding measured thermal maps of shape `(223, 280)`. This experiment
uses the measured output maps only; it does not feed them to the FVM or
interpret unidentified telemetry columns.

For every map, the experiment records minimum, maximum, mean, median, standard
deviation, range, 95th and 99th percentiles, and the hottest pixel's row and
column indices. It also summarizes pooled map temperatures and pixel-wise
differences between consecutive stored maps. Figures show a representative
map, maps with the highest maximum and mean temperatures, selected maps in
stored order, and mean/maximum temperatures across all maps. The stored-map
order is relative sequence order, not elapsed seconds; no heating rate is
calculated.

Temperatures are displayed in Celsius because that is the dataset's documented
output unit. Hotspot positions are array row and column indices because the
dataset does not include a verified pixel-to-die coordinate mapping. No
physical dimensions or orientation are inferred.

Run from the repository root:

```bash
python -m experiments.run_ryzen_thermal_analysis
```

The command validates the expected input and output shapes and writes
`results/ryzen_measured/tables/measured_map_statistics.csv`,
`results/ryzen_measured/tables/consecutive_map_changes.csv`, and PNG figures
under `results/ryzen_measured/figures/`.

The two experimental paths remain distinct:

- **Measured Ryzen dataset path:** analyzes actual measured Ryzen thermal maps
  and map-to-map differences. It does not drive the FVM with measured Ryzen
  power and does not provide quantitative physical validation of the FVM.
- **Synthetic simulation path:** uses generated heat-source inputs with the
  existing FVM, CG, PCG, and Markov-based experiments. Its simulated
  temperatures are not measured Ryzen temperatures.

## Ryzen telemetry analysis

The ordered channel names are recorded in
[`data/metadata/CPU_R7_4800U_channels.json`](data/metadata/CPU_R7_4800U_channels.json),
attributed to the dataset maintainer's public notes. The manifest records
unit-status qualifications: effective frequency is documented in MHz,
P-state and PMU counter units/encodings are not supplied for this acquisition,
package/core power is uProf-estimated telemetry in W, and socket temperature
is documented in °C with a Tctl reference. The pickle does not record its
uProf version or collection settings.

`src/ryzen_telemetry.py` validates the `(100, 100, 158)` telemetry tensor,
extracts documented channel groups, and reconstructs the 199 unique frames
from the stride-one windows after verifying their overlap. The reproducible
analysis writes channel statistics, named unique-frame data, documented
map/window relative pairing, and telemetry plots:

```bash
python -m experiments.run_ryzen_telemetry_analysis
```

Outputs are written to the separate `results/ryzen_telemetry/` directory. The
script refuses to overwrite an existing directory; reruns should specify a
new path with `--output-dir`. Relative plot time is
`frame_index / 60` seconds from frame zero, using the dataset notes' nominal
60 Hz rate; it is not absolute timestamp data, and the notes mention a
possible small metric-to-camera offset. Thermal-map pairing follows the
published window-endpoint description. The nominal 50 µm/pixel camera pitch
does not define exact die registration.

The real telemetry analysis is descriptive. Package/core power remains a
telemetry covariate and is not converted to spatial heat flux or connected to
the FVM. Measured temperature maps are not FVM sources. The measured-map,
telemetry, SVM-category, and illustrative numerical FVM paths remain separate;
no calibrated Ryzen FVM prediction is claimed.

## SVM thermal-category classification and illustrative FVM integration

`src/svm_thermal_classifier.py` provides a separate scikit-learn SVC path.
For each 100-frame telemetry window it extracts the mean and population
standard deviation of each of the 158 anonymous channels (316 features total).
Non-finite values become missing values and are imputed by a median imputer
inside a single `SimpleImputer` → `StandardScaler` → RBF `SVC` pipeline. The
pipeline uses balanced class weights. No undocumented channel names, units or
physical interpretations are assigned.

The supervised target is the mean of each corresponding measured thermal map,
in Celsius, divided into relative Low/Medium/High categories using empirical
one-third and two-third quantiles. This is a relative classification target,
not a processor operating mode or a fixed temperature threshold. The map
temperatures are target labels only; they are not included in telemetry input
features and are never passed to the thermal solver as heat sources.

The input windows are consecutive sliding windows of 100 telemetry frames,
advancing by one frame and overlapping by 99 frames. The dataset notes
describe synchronized 60 Hz metric and thermal capture, with a possible small
systematic timing offset. A split with no shared
raw telemetry frames needs 99 intervening stored windows. With only 100
windows, no non-empty chronological train/test split can meet that condition.
Accordingly, `run_svm` records the leakage-free holdout as unavailable. It
fits a full-data model for the requested scenario-selection demonstration and
saves training-fit/resubstitution metrics for diagnostics only; these are not
generalization results. The pickle itself contains no timestamps or channel
manifest; the upstream notes supply some acquisition and feature metadata, but
the SVM continues to treat telemetry columns anonymously and does not establish
a calibrated thermal source or physical generalization.

The integration in `src/svm_fvm_integration.py` maps predicted categories to
illustrative, uniform surface heat densities using a 60,000 W/m² reference
and relative factors `{Low: 0.25, Medium: 0.60, High: 1.0}`. It reuses the
existing FVM, `ThermalSolverAdapter`, and CG/PCG implementations (PCG by
default). This mapping is a scenario-selection assumption, not calibrated
Ryzen power. Its simulated temperatures are distinct from the measured Ryzen
maps and do not claim to reproduce them. The integration demo uses full-data
in-sample category predictions because the available windows cannot support a
purged holdout.

Run each experiment from the repository root:

```bash
python -m experiments.run_svm
python -m experiments.run_integration --method pcg
python -m experiments.run_integration --method cg
python -m experiments.run_all
```

SVM labels, predictions, in-sample diagnostics, configuration and figures are
saved below `results/real_dataset_svm/`. The explicitly illustrative solver
simulation, its configuration, per-step diagnostics and figures are saved
below `results/svm_fvm_illustrative/`. `run_all` reuses already-saved measured
map and synthetic numerical outputs by default, reports those reuse decisions,
and always executes SVM fitting and the SVM-to-FVM integration. Pass
`--force-numerical` to regenerate the existing measured and synthetic
experiments as well.

Key SVM outputs are `tables/thermal_category_labels.csv`,
`tables/svm_predictions.csv`, `tables/classification_metrics.csv`, and the
four figures `confusion_matrix_in_sample.png`,
`classification_metrics_in_sample.png`,
`thermal_category_distribution.png`, and
`actual_vs_predicted_categories_in_sample.png`. Key integration outputs are
`tables/svm_fvm_integration_results.csv`,
`figures/svm_selected_illustrative_fvm_temperature.png`, and
`figures/svm_selected_illustrative_fvm_temperature_trend.png`.

## Installation and verification

Use Python 3.10 or newer from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The unified pytest suite includes finite-volume mathematical checks, solver
and Markov tests, adapter/end-to-end integration checks, and experiment-data
consistency checks. Run a focused group with, for example,
`python -m pytest tests/test_finite_volume_assembly.py -q` or
`python -m pytest tests/test_solver_residuals.py tests/test_markov_probabilities.py -q`.

## Demonstrations and experiments

Member 1's illustrative chip demonstrations:

```bash
python -m experiments.member1_chip_demo
```

Member 2's synthetic CG/PCG and four-configuration repeated-solve comparisons:

```bash
python -m experiments.run_solver_comparison
python -m experiments.run_reuse_comparison
```

The approved Stage 3 scripts produce the seeded synthetic workload-aware
thermal run, solver comparison, and A–D repeated-solve measurements:

```bash
python -m experiments.run_solver_comparison --output-dir results/synthetic
python -m experiments.run_reuse_comparison --output-dir results/synthetic
python -m experiments.run_synthetic_thermal_simulation --output-dir results/synthetic
```

The Stage 3 methodology and artifact map are documented in
[`experiments/README_stage3.md`](experiments/README_stage3.md). Synthetic
outputs are kept under `results/synthetic/`; Member 2's earlier experiment
artifacts remain under `results/figures/` and `results/tables/`; Member 1's
demo outputs remain under `results/`. The legacy
`results/tables/dataset_feature_statistics.csv` contains descriptive
statistics for the supplied dataset only; it does not resolve feature
meanings. Relative chronology for the supplied Ryzen windows is established by
their adjacent-window overlap. The guarded real-dataset workload workflow
writes to `results/real_dataset/`, which has not been generated. Saved Stage 3
summary values are documented alongside their methodology in
`experiments/README_stage3.md`. Timing is machine-dependent, observed
small timing differences are not inferential evidence, and no optimization
claim should be made beyond the measurements and their variability. No real
dataset thermal simulation has been run as part of the synthetic experiments.

## Project structure

```text
src/                    thermal model, sparse assembly, solvers, workload, integration
tests/                  unified mathematical, solver, Markov, and integration tests
experiments/            member demos, dataset tools, and reproducible Stage 3 scripts
data/raw/               supplied CPU_R7_4800U dataset
results/                retained member artifacts and synthetic Stage 3 outputs
README_member1.md        detailed Member 1 thermal formulation notes
experiments/README_stage3.md  Stage 3 experiment methodology and outputs
```
