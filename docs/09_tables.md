<div dir="ltr">

# Table file guide

The folder `Tables/` contains results for all steps (105 files CSV) and file `Final_Summary.xlsx`. Each filename starts with its generating step number, Tables use encoding UTF-8 and comma delimiters.

> **Important:** Tables for Steps 24–36 (including `Final_Summary.xlsx`) retain the **original results** before the terrain rule, unchanged. The chapter's adopted figures (version v3) come from Step 38: `Revision_TerrainRule/38_terrain_rule_summary.csv` (key results: original versus revised) and `Revision_TerrainRule/38_terrain_rule_numbers.json` (every chapter estimate in cells, area = cell count × 0.0009 km²). Tables from Steps 01–23 and 29a–31 (Built-up maps) were unaffected by the rule.

> **November update 2026:** Current modeling and projection results come from Step 63 (model M2) in `Revision_TerrainDrivers/`, see final section.

Common column conventions:

- `class`: 1 built-up, and 0 non-built-up. `zone`: `South` or `City` or `North-resorts`. `block`: block ID (1 km²). `fold`: fold ID (1–5). `x` and `y`: cell-center coordinates (EPSG:32636), and `row` and `col`: reference grid indices.
- `stratum`: sample stratum: `urban` built-up, and `desert_bright` and `desert_dark` bright and dark desert, and `rock_mountain` rocks and slopes, and `sabkha` sabkhas, and `vegetation_garden` gardens, and `water_aoi` inland water, and `sea_nearshore` and `sea_shallow` and `sea_deep` nearshore, shallow and deep marine waters, and `gravel_plain` gravel plain, and `grey_plain` grey plain points.
- `count_x900_km2`: Area = cell count × 900 m ², and `pixelArea_km2`: geodesic area from Earth Engine for comparison.
- `TP` and `FP` and `FN` and `TN`: confusion matrix entries for built-up land (or growth).

## Phase one: Reference grid and map for 2003

| File | Contents |
|---|---|
| `01_study_area_grid_summary.csv` | Grid and study area parameters (the coordinate system, cell, dimensions, areas) |
| `01_landsat_native_grid_check.csv` | Check native Landsat alignment against the reference grid for all dates (PASS) |
| `02_landsat2003_inventory.csv` | Scene inventory for Landsat 5 for 2003: Date, path and row, cloud fraction, coverage and valid cell share within the study area |
| `02_landsat2003_inventory_dates.csv` | Inventory by acquisition date |
| `02_landsat2003_inventory_summary.csv` | Inventory summary: Scene and date counts and distribution of valid observations per cell |
| `03_composite2003_scenes.csv` | Scenes used in the composite for 2003 mosaic priority |
| `03_feat2003_stats.csv` | Predictor stack band statistics (valid values, minimum and maximum, percentiles, out-of-range values 0–1) |
| `04_seed_thresholds.csv` | Thresholds computed for 2003 (`T_ghsl` and `T_s` and `T_v` and `T_w` and `E_sea` and `D_ns` and `T_vis`) constants and derivations |
| `04_threshold_comparison.csv` | Otsu versus stricter threshold (0.3) application of rule 90% of the blocks |
| `04_candidate_counts.csv` | Candidate cell counts per stratum, built-up seed filtering stages, sensitivity to distance from buildings |
| `04_ghsl_built_fraction_distribution.csv` | Built-up fraction distribution in GHSL per epoch |
| `05_samples_2003.csv` | Initial training samples (398 samples) coordinates, stratum, zone, block, fold and predictors |
| `05_sample_allocation_2003.csv` | Non-built-up sample allocation by built-up spectral envelope |
| `05_folds_2003.csv` | Five-fold composition (blocks and samples) |
| `05_separability_2003.csv` | Separability (Jeffries–Matusita) between each stratum and built-up land |
| `SpatialCV_2003.csv` | Spatial validation by fold for both predictor sets (12 predictors, without elevation) |
| `06_cv_diagnostics_2003.csv` | Spatial validation diagnostics: pooled confusion matrix, built-up classification rate by stratum, built-up recall by zone, variable importance, out-of-bag error |
| `06_cv_predictions_2003.csv` | Cross-validated predictions per sample for both sets |
| `06_elevation_sensitivity_2003.csv` | Elevation decision rule: mean, standard deviation and difference by metric |
| `07_urban_area_2003_provisional.csv` | Preliminary built-up area |
| `07_map_diagnostics_2003_provisional.csv` | Preliminary map diagnostics: potential false alarms (built-up cells farther than 300 m from buildings in GHSL) by zone |
| `08_gravel_samples_2003.csv` | Gravel plain samples (47 samples) |
| `09_experiments_2003.csv` | Baseline and two experiments A and B decision rule application |
| `09_cv_experiments_2003.csv` | Fold metrics for three models |
| `11_greyplain_samples_2003.csv` | Grey plain samples (56 samples) researcher labels |
| `11_greyplain_comparison_2003.csv` | Two-model comparison A and A2 |
| `11_cv_greyplain_2003.csv` | Fold metrics for both models A and A2 |
| `13_review_changes_2003.csv` | Blind-review audit trail (128 points): previous label, review, action |
| `13_samples_A3_2003.csv` | Model samples A3 after review (437 samples) |
| `13_comparison_2003.csv` | Model comparison A and A2 and A3 |
| `13_cv_2003.csv` | Fold metrics for three models |
| `14_balance_test_2003.csv` | Balancing test: A3 versus A3b rule application |
| `14_cv_balance_2003.csv` | Fold metrics for both models |
| `14_model_A3b_2003.csv` | Adopted model specification A3b: predictors, classifier and parameters, sample counts by stratum, validation metrics, area, plausibility checks |
| `14_samples_A3b_2003.csv` | Model samples A3b (142 built-up / 142 non-built-up) |
| `14_urban_area_2003_A3b.csv` | Built-up area on map A3b by zone |
| `15_sensitivity_2003.csv` | Five-model sensitivity table (A and A2 and A3 and A3b and A3c) using identical reviewed samples |
| `15_cv_sensitivity_2003.csv` | Fold metrics for sensitivity analysis |
| `15_samples_A3c_2003.csv` | Model samples A3c after random oversampling (column `copy`: 0 for originals and 1 for duplicates) |
| `16_urban_area_2003_Final.csv` | Mapped area for 2003 frozen: total, civilian, by zone |

## Phase two: Map for 2014

| File | Contents |
|---|---|
| `17_landsat2014_inventory.csv`, `_dates.csv`, `_summary.csv` | Scene inventory for Landsat 8 for 2014 (Same structure as tables for Step 02) |
| `18_composite2014_scenes.csv`, `18_feat2014_stats.csv` | Composite scenes for 2014 predictor statistics |
| `19_seed_thresholds_2014.csv`, `19_threshold_comparison_2014.csv`, `19_candidate_counts_2014.csv`, `19_ghsl_built_fraction_distribution_2014.csv` | Thresholds for 2014 candidates (Same structure as tables for Step 04) |
| `20_samples_2014.csv`, `20_gravel_samples_2014.csv`, `20_sample_allocation_2014.csv`, `20_folds_2014.csv`, `20_separability_2014.csv` | 2014 samples initial (Same structure as tables for Steps 05 and 08) |
| `22_review_changes_2014.csv` | Blind-review log for 2014 (181 points) |
| `22_samples_reviewed_2014.csv` | Reviewed samples (446 samples) |
| `22_samples_balanced_2014.csv` | Balanced samples A3b (141 / 141) |
| `22_cv_2014.csv` | Spatial validation metrics by fold |
| `22_model_2014.csv` | Model specification for 2014: review outcome, samples, validation metrics, commission rate by stratum, built-up recall by zone, area |
| `22_urban_area_2003_2014.csv` | Built-up area comparison between 2003 and 2014 by zone |
| `23_urban_area_change_2003_2014.csv` | Change 2003–2014 after urban persistence rule, magnitude of inconsistency |

## Phase three: Calibration 2003–2014 (original results)

| File | Contents |
|---|---|
| `24_growth_2003_2014.csv` | roads, growth, inconsistent cells, calibration domain, growth by zone (total and civilian) |
| `25_drivers_2003_stats.csv` | Six driver statistics at baseline 2003 |
| `25_driver_correlations_2003.csv` | Spearman driver correlation matrix |
| `26_rf_samples_2003_2014.csv` | Growth probability model samples (cell, class, block, fold, driver values) |
| `26_rf_cv_2003_2014.csv` | Spatial validation metrics by fold (AUC and F1 precision and recall at 0.5) |
| `26_rf_importance_2003_2014.csv` | Permutation importance of drivers (decrease in AUC) and impurity-based importance |
| `27_ca_calibration_grid.csv` | Results for eighteen CA parameter combinations (mean FoM standard deviation, hits, misses and false alarms) |
| `27_ca_selected.csv` | Selected combination and probability-only model |
| `27_leapfrog_2003_2014.csv` | Leapfrog growth share using windows of 3 × 3 and 5 × 5 and 7 × 7 |
| `27b_regional_demand_sensitivity.csv` | Pooled versus regional demand by zone |
| `27b_regional_demand_decision.csv` | Single refinement decision |
| `28_predicted_2025_summary.csv` | Frozen prediction summary for 2025 probability-only baseline: Eligible cells, demand, growth by zone, areas, frozen prediction checksum |

## Phase four: Map for 2025 and validation

| File | Contents |
|---|---|
| `29a_landsat2025_inventory.csv`, `_dates.csv`, `_summary.csv` | Scene inventory for Landsat 8 and 9 for 2025 |
| `29b_composite2025_scenes.csv`, `29b_feat2025_stats.csv` | Composite scenes for 2025 predictor statistics |
| `29c_seed_thresholds_2025.csv`, `29c_threshold_comparison_2025.csv`, `29c_candidate_counts_2025.csv`, `29c_ghsl_built_fraction_distribution_2025.csv` | Thresholds for 2025 candidates (including `T_s` = 8.075° used in the terrain rule) |
| `29d_samples_2025.csv`, `29d_gravel_samples_2025.csv`, `29d_sample_allocation_2025.csv`, `29d_folds_2025.csv`, `29d_separability_2025.csv` | samples 2025 initial |
| `30_review_changes_2025.csv` | Blind-review log for 2025 (192 points) |
| `30_samples_reviewed_2025.csv`, `30_samples_balanced_2025.csv` | Reviewed samples (486) after balancing (192 / 192) |
| `30_cv_2025.csv`, `30_model_2025.csv` | Spatial validation metrics by fold, and model specification 2025 (Same structure as table for Step 22) |
| `30_urban_area_2003_2014_2025.csv` | Built-up area by zone across all three dates |
| `31_freeze_2025.csv` | Map freeze metadata observed in 2025 map, checksum and western junction |
| `32_validation_2025.csv` | Validation (original results): Three models with and without the junction, all metrics |
| `32_validation_multires_2025.csv` | Multiresolution agreement (30, 90 and 150 m) relative to the null model |
| `32_validation_by_zone_2025.csv` | Validation by zone |

## Phase five: Recalibration and projections for 2035 (original results)

| File | Contents |
|---|---|
| `33_rf_samples_2014_2025.csv`, `33_rf_cv_2014_2025.csv`, `33_rf_importance_2014_2025.csv` | Growth probability model for 2014–2025 (Same structure as tables for Step 26) |
| `33_ca_calibration_grid_2014_2025.csv`, `33_ca_selected_2014_2025.csv` | CA recalibration and selected parameters |
| `33_leapfrog_2014_2025.csv` | Second-period leapfrog growth |
| `34_predicted_2035_summary.csv` | Business-as-usual scenario: demand, eligible cells, built-up area by zone, checksum |
| `35_scenarios_2035.csv` | Three-scenario comparison: areas by zone, overlap with business-as-usual growth, growth on slopes, within coastal setbacks and in wadis, distance to development in 2025, new patch count and mean size, infill |

## Finalization

| File | Contents |
|---|---|
| `37_intrarater_2003.csv` | (absent from current project tables) generated by `scripts/37_intrarater_2003.py --score`: Pointwise agreement between original and repeated labels, overall agreement |
| `Final_Summary.xlsx` | Summary compiled from step tables (original results) in seven sheets: `Classification_CV`, and `Urban_areas`, and `Growth`, and `RF_growth_model`, and `CA_calibration`, and `Validation_2025`, and `Scenarios_2035`, each sheet identifies its source table |

## results from Step 38 (Adopted figures)

| File | Contents |
|---|---|
| `Revision_TerrainRule/38_terrain_rule_summary.csv` | Key results in two columns: after the terrain rule, and original |
| `Revision_TerrainRule/38_terrain_rule_numbers.json` | All chapter figures v3: areas by zone, growth, leapfrog growth, two random forest models (AUC and F1 importance), two calibration grids, prediction for 2025, all validation variants, demand, and scenarios |

## Results of Steps 63a–65 (Current adopted figures)

| File in `Revision_TerrainDrivers/` | Contents |
|---|---|
| `preregistration_terrain_drivers.md` | Preregistration of physical drivers, and amendments (A) and (B) |
| `63_numbers_M0.json`, `63_numbers_M1.json`, `63_numbers_M2.json` | All results for model: AUC driver importance, two calibration grids, and validation (full domain and excluding the junction), and scenarios for 2035 and 2045 by zone and constraint |
| `63_adopted.txt` | Model selected under the adoption rule (M2) |
| `63_driver_correlations_M2.csv` | Spearman correlation matrix for twelve drivers (Appendix 5-11) |
| `63a_geology_units.csv` | Eleven rock units: group, area, percentage and civilian built-up cells 2025 (Appendix 5-10) |
| `63a_georef_check.txt` | Geological map transfer accuracy |
| `65_net_demand_sensitivity.json` | sensitivity 2035 and 2045 for net demand (table 5-15) |
| `63_run_log.txt` | Run log |

</div>
