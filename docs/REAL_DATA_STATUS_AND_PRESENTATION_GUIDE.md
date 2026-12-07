# Real Ryzen Data Status and Presentation Guide

**Audit date:** 2026-12-07
**Branch:** `feature/svm-thermal-integration`
**Decision:** No-go for a physically calibrated Ryzen-driven FVM result with the evidence currently encoded in this project. Keep measured Ryzen analysis as the empirical result; present the FVM and Krylov methods separately, without synthetic solver numbers as project results.

## Dataset facts and recently recovered metadata

The supplied `data/raw/CPU_R7_4800U.pkl` is a trusted pickle containing only `input` and `output`. Local inspection confirms `input` shape `(100, 100, 158)` (`float64`) and `output` shape `(100, 223, 280)` (`float32`); the telemetry and map arrays are finite. The measured maps are in degrees Celsius. Neighboring telemetry windows share exactly 99 frames, so the stored windows represent stride-one relative chronology.

Metadata absent from the pickle has since been found in the dataset maintainer's public [`DATASET_NOTES.md`](https://github.com/sheldonucr/commercial_thermal_map_dataset/blob/main/DATASET_NOTES.md), updated 2026-11-28. It provides the ordered channel names. The Ryzen layout is:

| Indices | Documented channels |
|---|---|
| 0–15 | Thread 0–15 effective frequency |
| 16–31 | Thread 0–15 P-state |
| 32 | `socket0-package-power` |
| 33–40 | `core0-power` through `core7-power` |
| 41 | `socket0-temperature` |
| 42–157 | Named sampled PMU event counters |

The same upstream notes state that telemetry and thermal images are acquired synchronously at nominal 60 Hz, with a possible small systematic timing offset, and that the thermal camera resolves 50 µm/pixel with images cropped to the processor region. The associated [dissertation's dataset-construction section](https://escholarship.org/content/qt2bh104zn/qt2bh104zn.pdf) says each thermal frame is paired with its nearest valid telemetry sample and time-series inputs are sliding histories ending at the map time. These sources support a nominal frame interval of 1/60 s, but the pickle contains no absolute timestamps. The 223 × 280 image therefore covers a nominal 11.15 × 14.00 mm at that pixel pitch; this is the cropped image extent, not a verified die outline or core-coordinate registration.

The [AMD uProf User Guide](https://docs.amd.com/r/en-US/57368-uProf-user-guide/Metrics?contentId=S44Q3KhWg06QdhN55P00Hg) defines Power as estimated average power over the sampling period, reported in watts and available at core and package level; Frequency is in MHz; package Temperature is in Celsius referenced to Tctl. Thus index 32 and indices 33–40 can be treated as **uProf-estimated package/core power telemetry**, once this general documentation is matched to the exact collection setup. They are not calorimetric readings or a spatial die-power map. The project now vendors the ordered 158-name manifest at `data/metadata/CPU_R7_4800U_channels.json`; the existing SVM feature extractor still treats its input channels anonymously. See also the [dataset paper](https://doi.org/10.1145/3670474.3685963) and [RealMaps imaging paper](https://sheldonucr.github.io/published_papers/ml21_real_time_full.pdf).

The upstream imaging description identifies an exposed die surface imaged with an IR camera and a bottom-side Peltier/liquid-cooling arrangement. The saved dataset does not supply exact Ryzen image origin/orientation, die boundary registration, coolant/sink temperature, Peltier settings, effective heat-transfer coefficient, die thickness, or per-run identifiers. The current project branch's Git history contains no earlier copy of the new upstream manifest.

## Data-to-model status

The existing SVM features are still computed anonymously as 158 per-channel temporal means followed by 158 population standard deviations (316 features per sample). The measured-map means create empirical relative labels at **46.143967 °C** and **46.824673 °C**, with counts **34 / 33 / 33** for Low / Medium / High. These are dataset-relative thermal categories, not CPU operating limits.

The chronological SVM holdout is unavailable: the windows overlap by 99 frames, and with only 100 stored samples a 99-window purge leaves no nonempty independent training and test sets. The saved 85% accuracy, confusion matrix, and classification report are full-data training-fit/resubstitution diagnostics, not held-out performance. The integration script fits and predicts on all 100 samples, then maps those in-sample categories to the assumed uniform heat densities 15,000 / 36,000 / 60,000 W/m². Those source values are not derived from the Ryzen power channels. Measured thermal maps are not sent to the PDE solver.

| FVM input | Current project value or evidence | Status |
|---|---|---|
| Grid and modeled die dimensions | 31 × 31 cells over 0.01 × 0.01 m in SVM–FVM demo | Assumed; not registered to the measured crop |
| Initial temperature | 300 K | Assumed |
| Density, specific heat, conductivity | 2330 kg/m³, 700 J/(kg·K), 130 W/(m·K) | Defaults without a Ryzen-specific cited source in project |
| Die thickness and time step | 0.0005 m; 0.0001 s | Assumed; timestep does not match nominal 60 Hz capture |
| Sink temperature and vertical cooling | 300 K; 10,000 W/(m²·K) | Assumed; acquisition setup is described, but numeric conditions are not supplied |
| Lateral boundary | Insulated / zero normal flux | Chosen model assumption |
| Current heat source | Low/Medium/High illustrative constants | Assumed; not measured Ryzen input |
| Available real power covariates | Index 32 package power; 33–40 core power; uProf estimates in W per AMD guide | Real dataset telemetry, but not spatially registered die heat flux |
| Measured temperature maps | 100 maps in °C; 50 µm/pixel nominal | Direct measured map observations; exact die registration and thermal boundary values still missing |

The backward-Euler FVM and sparse assembly are mathematically coherent, but no existing saved FVM temperature is an empirical Ryzen result. Using measured package power in the FVM would require at least a defensible map from package/core power to spatial source density. Spreading total package power uniformly over the cropped image could be computed, but uniform deposition over that crop is an additional physical assumption, not a measurement. Calibrating cooling/source parameters against the same 100 maps would also be a fitted model, not independent physical validation. For these reasons, do not create a “real Ryzen FVM” output for the current submission.

## Results: presentation use

The named telemetry descriptive analysis is generated by
`python -m experiments.run_ryzen_telemetry_analysis` and saved separately in
`results/ryzen_telemetry/`. It reports statistics across the 199 reconstructed
unique telemetry frames and provides named channel values and nominal relative
timeline/plots. The time axis uses the public nominal 60 Hz rate, with frame
zero as its origin; no absolute timestamp is available, and the dataset notes
mention a possible small metric-to-camera offset. Package/core power is
uProf-estimated telemetry and is not connected to the FVM source term. This
analysis is not a calibrated thermal simulation. The script refuses to
overwrite an existing output directory; reruns should use a new `--output-dir`.

### Safe empirical Ryzen results

The following are derived from the actual dataset and can be presented with their limitations stated:

- `results/ryzen_measured/tables/measured_map_statistics.csv`
- `results/ryzen_measured/tables/consecutive_map_changes.csv` — changes per stored map step, not per second.
- `results/ryzen_measured/figures/representative_measured_map.png`
- `results/ryzen_measured/figures/highest_maximum_measured_map.png`
- `results/ryzen_measured/figures/highest_mean_measured_map.png`
- `results/ryzen_measured/figures/selected_stored_maps.png`
- `results/ryzen_measured/figures/temperature_statistics_across_maps.png`

Axes are pixel indices; use °C. Do not label pixel locations in millimetres or give map-to-map changes a time rate.

The SVM label distribution and training-fit diagnostics may be shown only as an exploratory machine-learning analysis. Suitable caveat figures are `results/real_dataset_svm/figures/thermal_category_distribution.png`, `confusion_matrix_in_sample.png`, `classification_metrics_in_sample.png`, and `actual_vs_predicted_categories_in_sample.png`. Explicitly call the last three in-sample. The SVM outputs do not establish power prediction or generalization.

### Exclude as final Ryzen results

- **Exclude all numerical output under `results/synthetic/`**: generated workloads, transition matrices, heat-source maps, solver benchmark timings, and FVM temperatures are synthetic experiments.
- **Exclude `results/svm_fvm_illustrative/` numerical temperatures and figures**: SVM classes select assumed heat sources, not measured source data.
- **Exclude root `results/` Member 1 demo plots/histories** (`one_*`, `multiple_*`, `changing_workload_*`): manually selected illustrative heat maps and parameters.
- **Exclude legacy `results/figures/` and `results/tables/` CG/PCG/reuse comparisons as Ryzen evidence**. They are older solver benchmarks, not measured thermal results.

The root README already keeps synthetic and illustrative outputs in separate directories; this guide clarifies that those paths are not part of the final real-data results. Do not delete or overwrite them as part of presentation preparation.

## Feasibility and minimum follow-up

**GO:** measured-map descriptive analysis. The existing map statistics and figures use actual °C-valued output data.

**Limited GO:** exploratory SVM analysis. It uses real telemetry and real map-derived labels, but all reported classification metrics are resubstitution metrics because a leakage-free holdout is impossible in this sample.

**NO-GO for calibrated/validated FVM:** although named package/core power telemetry, nominal cadence, and image pitch are now documented, they do not define a spatial heat-source map or the numeric thermal boundary/material parameters needed by this FVM. Keep the approved FVM and Krylov implementations intact and present them as the numerical-method contribution, not as a validated Ryzen simulation.

Before attempting a physically interpretable FVM comparison, obtain or establish: (1) exact uProf collection/version and channel semantics for this file; (2) a defensible spatial allocation of package/core power to the modeled silicon region, or spatial power maps; (3) die boundary/origin/orientation registration; (4) die thickness and cited material properties; (5) actual cooling/sink conditions or a separately justified calibration protocol; and (6) precise pair timing/offset and run/workload identifiers. Do not infer these from array statistics.

Once these are supported, add a separate real-data path and tests; retain the existing assembly, CG, PCG, Jacobi preconditioner, warm starts, and preconditioner reuse. The measured maps should be aligned observations/validation targets or an initial condition only when their time and domain are verified; they must never be used as heat sources. A new real-data path must report source provenance, assumptions, calibration/validation split, residuals, and map error. Preserve existing artifacts and do not claim PCG speedup without reproducible measurements on those systems.

## Suggested presentation wording

**Methodology:** “We analyzed the supplied AMD Ryzen 7 4800U thermal-map sample, which contains 100 measured 223 × 280 temperature maps in °C paired with 100 windows of 100 telemetry frames and 158 channels. Public dataset notes provide the channel manifest and nominal 60 Hz acquisition cadence. Our SVM uses per-channel window means and standard deviations to classify map-derived relative temperature categories. Because adjacent windows overlap by 99 frames, no independent leakage-free chronological test split is available; the reported classifier metrics are training-fit diagnostics. We also implemented a cell-centred finite-volume heat model and CG/PCG solvers. The current FVM source and thermal parameters are illustrative assumptions, so FVM outputs are not presented as Ryzen measurements or validation.”

**Results:** “The measured-map analysis reports descriptive temperature statistics and pixel-index visualizations from the Ryzen dataset. The relative category thresholds are 46.143967 °C and 46.824673 °C, with 34 Low, 33 Medium, and 33 High samples. The SVM’s 85% accuracy is resubstitution accuracy on the same 100 samples used to fit the classifier, not independent test accuracy. Synthetic solver benchmarks and illustrative FVM temperatures are excluded from the real-data results.”

**If asked why maps do not directly provide the FVM heat source:** “A temperature field is the response of a thermal system, while the FVM source term is heat input per area. Recovering heat input requires a physical model plus material, geometry, timing, and boundary conditions. The dataset includes uProf-estimated package/core power telemetry, but not its spatial distribution across registered die cells or the numeric cooling/material inputs needed here. We therefore do not convert measured temperatures into heat sources or claim calibrated FVM validation.”

## Verification scope

The telemetry analysis and its tests use the actual dataset for the generated
results. Test-only toy arrays validate functions and are not reported as
experimental results. Existing synthetic and illustrative result directories
remain untouched and excluded from real-Ryzen claims.
