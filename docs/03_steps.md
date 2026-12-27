<div dir="ltr">

# Workflow (01–38)

The workflow comprises 38 sequential steps, each with a numbered script in `scripts/`. Each script:

- Reads outputs from earlier steps, and reuses functions as needed (loaded via `importlib`) instead of duplicating them, to ensure consistent processing across years.
- Automatically validates each exported layer (coordinate system, cell size, dimensions, origin, and values of NoData), and stops if any check fails.
- Requires this flag to overwrite a different output `--overwrite` (except Step 36 which recopies final products and rebuilds the summary from source files on every run, and the option `--score` in Step 37 which always writes the agreement table).
- Writes tables to `Tables/` using the same numeric prefix (and Step 38 in `Revision_TerrainRule/`).

Notation: `U_t` frozen built-up map for t, and `R_t` desert road cells, and `T_s` slope threshold, and `T_v` threshold for NDVI, and `T_w` threshold for MNDWI, and `E_sea` maximum water elevation.

> **Note on script comments:** Comments are in English, and sometimes refer to `CLAUDE.md`, the internal project rules and decision log, excluded because it contains internal information. The methodological details appear in [Methods](04_methods.md) and [Decision rules](05_decisions.md) and [Limitations](08_limitations.md). The word author in comments refers to the researcher, and "Step N" refers to Step N in this guide.

---

## Phase one: Reference grid and built-up map for 2003

### 01 — Reference grid and study area
`scripts/01_setup_grid.py`

- **Objective:** Create project directories, and define a common reference grid for all layers.
- **Inputs:** `AOI/Safaga_AOI.shp`.
- **Processing:** Verify that the coordinate system is EPSG:32636 and dissolve boundaries, Build a grid of 30 m aligned with native Landsat pixels (cell edges at 30k + 15 m) extended outward to cover the study area, Verify that Google Earth Engine reproduces the boundary, and confirm native alignment of all Landsat scenes covering the study area across the three dates.
- **Outputs:** `Model/grid_config.json`, and `AOI/Safaga_AOI_dissolved_32636.gpkg`, and `Tables/01_*.csv`.
- **Result:** grid 258 × 628 cells (145.82 km²), study area 103.41 km², Landsat scene alignment verified. (The cell count under the cell-center rule, 114,896 cells, is calculated in Step 02.)

### 02 — Scene inventory for Landsat 5 for 2003
`scripts/02_landsat2003_inventory.py`

- **Objective:** Assess scene availability, acquisition dates and valid observations per cell, without compositing.
- **Processing:** scenes `LANDSAT/LT05/C02/T1_L2` for the year 2003 in full. Valid cell: data in all six bands, with no flags set for bits QA_PIXEL number 1 and 3 and 4 (dilated cloud, cloud, and cloud shadow), and QA_RADSAT = 0. The cell-center rule defines study cells using a grid-aligned polygon passed to Earth Engine.
- **Outputs:** `Tables/02_landsat2003_inventory*.csv`.
- **Result:** 114,896 cells within the study area, and 13 scenes on 7 acquisition dates, all between 23 June and 13 October despite a full-year search. The two search windows for 2014 and 2025 were therefore limited to 1 June to 31 October, restricting imagery across years to June–October.

### 03 — Composite 2003 and predictor stack
`scripts/03_composite2003_features.py`

- **Objective:** Build a median composite for 2003 and a stack of 12 predictors (`feat2003`) on the reference grid.
- **Processing:** One observation per date (combine the two rows 041 and 042 into a mosaic, prioritizing the scene with greater coverage), mask clouds and saturation, convert digital numbers to reflectance `ρ = DN × 0.0000275 − 0.2`, compute the per-cell median, derive NDVI and NDBI and MNDWI and BSI from the composite, derive slope from SRTM in its native projection and bilinearly resample slope and elevation to the grid, export using `computePixels` with grid checks.
- **Outputs:** `2003/Safaga_feat2003.tif` (12 bands, float32), and `2003/Safaga_clearobs2003.tif`, and `Tables/03_*.csv`.
- **Result:** 5–7 valid observations per cell (mean 6.73), no reflectance values outside the range 0–1.

### 04 — Candidate sample seeds for 2003
`scripts/04_urban_seeds_2003.py`

- **Objective:** Identify high-confidence built-up and non-built-up candidates, without selecting final samples.
- **Processing:** Built-up seeds from GHS-BUILT-S (epochs 2000 and 2005, requiring built-up status in both epochs), Built-up fraction threshold `T_ghsl` using Otsu's method, test a stricter threshold (0.3) adopt only if it retains 90% of the blocks (1 km²) containing seeds. derive from the same year's data: `T_s` (99th percentile of persistent built-up slope), and `T_v` and `T_w` (maximum NDVI and MNDWI on bare slopes), and `E_sea`, and shallow and deep water ranges. Non-built-up strata: desert, rocks and slopes, sabkhas, gardens, inland water, and marine waters (nearshore, shallow and deep).
- **Outputs:** `Tables/04_seed_thresholds.csv`, and `04_threshold_comparison.csv`, and `04_candidate_counts.csv`, and `04_ghsl_built_fraction_distribution.csv` (large candidate file excluded).
- **Result 2003:** `T_ghsl` = 0.203 (Threshold 0.3 retained 77% of blocks only and was rejected), `T_s` = 8.63°, `T_v` = 0.140, `T_w` = 0.103, `E_sea` = 5.95 m, and 2,941 built-up seeds.

### 05 — Training samples for 2003
`scripts/05_samples_2003.py`

- **Objective:** Select balanced, spatially separated candidates.
- **Processing:** minimum spacing 90 m (seed 42). Allocate built-up samples across the three zones by built-up area share (use all seeds in sparse zones without replacing the shortfall), match the non-built-up sample count: 25 water samples (all study-area water cells after thinning, divide the remainder equally among nearshore, shallow and deep water), all garden cells after thinning, allocate remaining land samples by each stratum's overlap with the built-up spectral envelope (Mahalanobis distance 95%), giving more weight to easily confused surfaces. Split bright and dark desert using Otsu's threshold, assign blocks to five folds (`StratifiedGroupKFold`).
- **Outputs:** `Tables/05_samples_2003.csv` (samples with predictors), and `05_sample_allocation_2003.csv`, and `05_folds_2003.csv`, and `05_separability_2003.csv`.
- **Result:** 199 built-up samples (South 8, City 157, North 34) and 199 non-built-up samples.

### 06 — Spatial cross-validation and elevation testing
`scripts/06_spatialcv_2003.py`

- **Objective:** Evaluate the classifier using five spatial folds, and apply the preregistered elevation rule.
- **Processing:** `ee.Classifier.smileRandomForest` with 700 trees, minimum 2 per leaf, and 0.7 for sampling, and seed 42, metrics OA, Kappa, precision, recall F1 and IoU per fold, then mean and standard deviation. Rule: Exclude elevation unless removing it reduces mean F1 by more than 0.03.
- **Outputs:** `Tables/SpatialCV_2003.csv`, and `06_cv_diagnostics_2003.csv`, and `06_cv_predictions_2003.csv`, and `06_elevation_sensitivity_2003.csv`.
- **Result:** F1 decreased from 0.9003 to 0.8754 (0.0248 ≤ 0.03). Elevation was excluded, leaving eleven predictors.

### 07 — Preliminary map for 2003
`scripts/07_provisional_map_2003.py`

- **Objective:** Produce a preliminary map (provisional) for visual inspection.
- **Processing:** Train on all samples and classify the composite by majority vote, without a probability threshold, compute area, diagnose potential false alarms (built-up cells farther than 300 m from any built-up cell in GHSL).
- **Outputs:** `Tables/07_*.csv` (preliminary map excluded).
- **Result:** 24.85 km² (24% of the area). The classifier overestimated built-up land on the surrounding gravel plain, indicating a sampling gap.

### 08 — Gravel plain samples
`scripts/08_gravel_plain_samples_2003.py`

- **Objective:** Address underrepresentation with a new non-built-up stratum.
- **Processing:** Flat cells, excluding water and vegetation, above `E_sea`, farther than 300 m from any development in GHSL, within the City zone on the continuous plain supporting the city, use the same spectral envelope allocation rule, spacing 90 m, independent of model outputs.
- **Outputs:** `Tables/08_gravel_samples_2003.csv`.
- **Result:** 47 samples, visually confirmed by the researcher using field knowledge.

### 09 — Experiments A and B
`scripts/09_experiments_2003.py`

- **Objective:** Compare gravel plain samples alone (A) with the same samples plus three texture features (B).
- **Preregistered rule:** select B only if potential false alarm area declines by 30% or more without reducing F1 by more than 0.03.
- **Outputs:** `Tables/09_experiments_2003.csv`, and `09_cv_experiments_2003.csv`.
- **Result:** B increased potential false alarm area by 5.3% instead of reducing it, so the selected model was A (14.86 km²).

### 10 and 10b — Grey plain labeling sheets and consistency sample
`scripts/10_grey_plain_chips_2003.py` and `scripts/10b_grey_plain_intrarater_2003.py`

- **Objective:** Obtain expert labels for systematic points southwest of the city (for training only).
- **Processing:** Regular grid (spacing 300 m) based on extent alone → 57 points, Two thumbnails per point (630 × 630 m) true and false color from the composite for 2003. The researcher labels each point U or N or X. Step 10b selected a random sample 20% (11 points, seed 42) for subsequent relabeling.
- **Outputs:** `2003/labelling/grey_plain_labels_2003.csv`, and `grey_plain_intrarater_subset_2003.csv` (and sheets PDF excluded).
- **Result:** 0 U, and 56 N, and 1 X.

### 11 — Model A2 (Adding the grey plain)
`scripts/11_grey_plain_samples_2003.py`

- **Objective:** Add grey plain labels to the model samples A and compare both models on identical samples.
- **Outputs:** `Tables/11_*.csv`.
- **Result:** Grey plain commission declined from 48% to 14%. A conflict emerged with 33 built-up samples from GHSL in the eastern strip of the plain window, prompting blind review in Step 12.

### 12 — Blind visual review sheet for 2003
`scripts/12_east_strip_review_2003.py`

- **Objective:** Reassess less reliable training points without knowing their source or previous labels.
- **Review set (fixed before labeling):** all training points in the eastern strip (x 592.2–593.3 km, y 2956.0–2959.4 km), and every built-up sample from a cell GHSL with built-up fraction below 0.3.
- **Blinding:** random shuffling (seed 42) neutral codes, no coordinates, sources or model outputs, keep the separate key file closed until labeling is complete.
- **Outputs:** `2003/labelling/east_strip_review_labels_2003.csv` and `east_strip_review_KEY_2003.csv`.
- **Result:** 128 points, labels U 41, and N 30, and X 57.

### 13 — Applying the review: model A3
`scripts/13_apply_review_2003.py`

- **Rule:** Grey plain points receive blind labels, samples from GHSL are retained if confirmed and removed if contradicted or marked X, never switch classes, log every change.
- **Outputs:** `Tables/13_review_changes_2003.csv`, and `13_samples_A3_2003.csv`, and `13_comparison_2003.csv`, and `13_cv_2003.csv`.
- **Result:** 142 built-up samples versus 295 non-built-up (an imbalance outside the adopted standard).

### 14 — Balancing test: model A3b
`scripts/14_final_2003.py`

- **Preregistered rule:** A3b = samples A3 after random undersampling to match the built-up count, allocated proportionally across strata (at least one sample per stratum), adopt if F1 falls no more than 0.03 below A3.
- **Outputs:** `Tables/14_*.csv`.
- **Result:** F1 = 0.771 (A3b) versus 0.744 (A3), selected model A3b (142 / 142), Visual review revealed overclassification on the grey plain and in some gardens.

### 15 — Random oversampling test: model A3c and sensitivity analysis
`scripts/15_oversampling_2003.py`

- **Preregistered rule:** A3c = Randomly oversample built-up cells and retain all non-built-up samples, adopt if F1 falls no more than 0.03 below A3b and visual review passes.
- **Outputs:** `Tables/15_sensitivity_2003.csv` (Model sensitivity table A and A2 and A3 and A3b and A3c), and `15_cv_sensitivity_2003.csv`, and `15_samples_A3c_2003.csv`.
- **Result:** F1 = 0.727 (below A3b by 0.044). The team retained A3b. Grey plain overclassification remains a limitation. Area estimates across models ranged from 6.50 to 14.86 km².

### 16 — Freezing the map for 2003
`scripts/16_freeze_2003.py`

- **Objective:** Adopt map A3b as the final map for 2003 without modifying any cells, and calculate area.
- **Outputs:** `2003/Safaga_Urban_2003_Final.tif`, and `Tables/16_urban_area_2003_Final.csv`.
- **Result:** 11.85 km² total built-up area (11.46% of the area). Civilian area excludes the special-use zone (internal mask withheld from display).

---

## Phase two: Built-up map for 2014

Repeat the full procedure (Consistency rule): the eleven predictors, sample layers, balancing method A3b, classifier parameters, built-up definition, and blind-review protocol.

### 17 — Scene inventory for Landsat 8 for 2014
`scripts/17_landsat2014_inventory.py` — scenes `LANDSAT/LC08/C02/T1_L2` between 1 June and 31 October 2014, using functions from Step 02 unchanged. **Result:** 20 scenes on 10 dates.

### 18 — 2014 composite
`scripts/18_composite2014_features.py` — functions from Step 03 unchanged, rename bands from OLI (B2–B7) to match bands from TM to ensure consistent predictors and equations, without cirrus masking or inter-sensor conversion coefficients. **Outputs:** `2014/Safaga_feat2014.tif` and `Tables/18_*.csv`.

### 19 — 2014 seeds
`scripts/19_seeds_2014.py` — Logic from Step 04 using the two epochs GHSL 2010 and 2015. **Result:** `T_ghsl` = 0.198, `T_s` = 8.38°, `T_v` = 0.195, `T_w` = 0.048, `E_sea` = 7.45 m, 4,117 built-up seeds.

### 20 — 2014 samples
`scripts/20_samples_2014.py` — Logic from Steps 05 and 08. **Result:** 210 built-up samples (11 / 145 / 54) and 210 non-built-up and 47 gravel plain samples.

### 21 — Blind-review sheet for 2014
`scripts/21_review_sheet_2014.py` — Protocol from Step 12 also review built-up samples in planned road grids north of the city (x 591.3–593.2 km, y 2963.0–2968.0 km), label planned roads and undeveloped subdivisions as N. **Result:** 181 points, U 51, and N 66, and X 64.

### 22 — Model 2014
`scripts/22_model_2014.py` — Applying the review, balancing A3b, spatial validation, preliminary map, comparison with the map for 2003. **Result:** 141 / 141 samples, OA 0.848, and Kappa 0.666, and F1 0.776, and IoU 0.639, and built-up land 15.94 km².

### 23 — Freezing the map for 2014
`scripts/23_freeze_2014.py` — `2014/Safaga_Urban_2014_Final.tif` unchanged, apply the preregistered persistence rule (built-up land remains built-up) and quantify inconsistency between dates. **Outputs:** `Tables/23_urban_area_change_2003_2014.csv`.

---

## Phase three: Calibration for 2003–2014

> Original results here and below precede the terrain rule. The chapter's adopted figures (v3) come from Step 38, Comparison tables appear in [Key results](06_results.md).

### 24 — Road rule and growth layer 2003–2014
`scripts/24_roads_growth_2003_2014.py`

- **Road rule (adopted):** Road cell `R_t` a frozen built-up cell removed by morphological opening with a window of 3 × 3 (feature narrower than 90 m), in a connected component whose bounding box diagonal is at least 300 m, with surrounding built-up share no greater than 30% within a window of 7 × 7 (210 m).
- **Growth:** `G = U14 ∧ ¬U03 ∧ ¬R14` within the civilian zone.
- **Calibration domain:** civilian zone excluding built-up land in 2003 and roads in 2014.
- **Outputs:** `Drivers/Safaga_roads_2003.tif` and `_2014.tif`, and `Model/Safaga_Growth_2003_2014.tif`, and `Model/Safaga_CalibDomain_2003_2014.tif`, and `Tables/24_growth_2003_2014.csv`.
- **Original result:** 6,125 growth cells (5.51 km²). **After Step 38:** 5,265 cells (4.74 km²).

### 25 — Growth drivers at baseline 2003
`scripts/25_drivers_2003.py`

- **Drivers:** distance to civilian built-up land 2003, distance to roads in 2003, distance to the coast (water connected to the grid edge), slope, and distance to the main port (harbor basin northeast of the city, based on field knowledge), and distance to the city center.
- **Outputs:** `Drivers/drv2003_*.tif`, and `Tables/25_drivers_2003_stats.csv`, and `25_driver_correlations_2003.csv`.
- **Result:** Distance to the city center was excluded because it correlated with port distance (Spearman 0.971). Maximum correlation among retained drivers 0.68 originally (0.77 after Step 38, between built-up and road distances, calculated by `thesis_figures/driver_correlations.py`).

### 26 — Growth probability model 2003–2014
`scripts/26_rf_growth_2003_2014.py`

- **Eligible cells:** non-built-up in 2003 within the civilian zone, excluding roads in 2014 and water.
- **Samples:** all spatially thinned growth cells (90 m) and an equal random sample of thinned non-growth cells.
- **model:** `RandomForestClassifier` (700 trees, minimum 2 per leaf, 70% of samples per tree, square root of predictor count, seed 42), five-fold spatial validation using blocks of 1 km², AUC as the primary metric, Permutation importance on held-out folds.
- **Outputs:** `Model/Safaga_PRF_2003_2014.tif`, and `Model/Safaga_Eligible_2003_2014.tif`, and `Tables/26_*.csv`.
- **Original result:** AUC = 0.790 ± 0.022. **After Step 38:** 0.831 ± 0.024.

### 27 — Cellular automata calibration 2003–2014
`scripts/27_ca_calibration_2003_2014.py`

- **Transition potential:** `TP = P_RF × Ω′ × V`, where Ω built-up share within a window of N × N, and `Ω′ = max(Ω, ε)`, and `V = 1 + (−ln γ)^α`.
- **demand:** observed growth distributed over 11 years, each year the cells with highest potential convert (break ties by cell order).
- **Grid:** N ∈ {3, 5, 7}, and α ∈ {0, 0.5, 1}, and ε ∈ {0, 0.1}, with five simulations at α > 0.
- **Selection:** highest mean FoM (rounded to four decimals), break ties by smaller neighborhood, then α = 0 then ε = 0, compare with probability alone.
- **Outputs:** `Tables/27_ca_calibration_grid.csv`, and `27_ca_selected.csv`, and `27_leapfrog_2003_2014.csv`, and `Model/Safaga_Simulated_2014.tif`.
- **Original result:** N = 3, α = 0, ε = 0, FoM = 0.272. **After Step 38:** same combination, FoM = 0.2866 (tied with N = 5 the smaller option was selected).

### 27b — Single refinement round: Regional demand
`scripts/27b_regional_demand_2003_2014.py`

- **Preregistered rule:** allocate demand across the three zones if it improves FoM by at least 0.03.
- **Outputs:** `Tables/27b_*.csv`.
- **Result:** increase of 0.0005 only in the original run (and a decrease of 0.0041 after Step 38), so pooled demand was retained.

### 28 — Prediction for 2025
`scripts/28_predicted_2025.py`

- **Design:** Start from the map for 2014 frozen, update dynamic drivers using conditions in 2014, reuse the random forest without retraining (first verify reproduction of the probability surface), calibrated parameters, and unchanged demand (rate 2003–2014 × 11 years).
- **Freeze:** Save prediction and probability-only baseline with status " frozen " and checksum SHA-256, both committed to Git before requesting imagery for 2025.
- **Outputs:** `2025/Safaga_Urban_2025_Predicted.tif`, and `Model/Safaga_Predicted_2025_PRFonly.tif`, and `Tables/28_predicted_2025_summary.csv`.

---

## Phase four: Map for 2025 and validation

### 29a–29e — Inventory for 2025 composite, seeds, samples and review sheet
`scripts/29a_landsat2025_inventory.py` to `scripts/29e_review_sheet_2025.py` — Rerun scripts from 2014 without changes, using inputs for 2025: Landsat 8 and 9 between 1 June and 31 October 2025, and the epochs GHSL 2015 and 2020. **Results:** 38 scenes on 19 dates, `T_ghsl` = 0.204, `T_s` = 8.08°, `T_v` = 0.179, `T_w` = 0.037, `E_sea` = 7.45 m, 223 built-up samples (15 / 142 / 66), review sheet with 192 points (U 104, N 66, X 22).

### 30 — Model 2025
`scripts/30_model_2025.py` — Same procedure as Step 22, without loading the frozen prediction. **Result:** 192 / 192 samples, OA 0.824, and Kappa 0.636, and F1 0.783, and IoU 0.648, and built-up land 17.18 km².

### 31 — Freezing the map observed in 2025
`scripts/31_freeze_2025.py` — `2025/Safaga_Urban_2025_Observed.tif` unchanged, flagging the western junction (x 588.5–590.4 km, y 2958.8–2960.8 km) known partial commission error, and checksum SHA-256.

### 32 — Validating the prediction for 2025
`scripts/32_validation_2025.py`

- **Rules (preregistered and committed with the script before comparison):** Observed growth `U25 ∧ ¬U14 ∧ ¬R25`, civilian evaluation domain, excluding water, excluding built-up land in 2014, excluding roads in 2025. Three models: RF–CA, probability alone, and the null model "no change". Metrics: hits, misses, false alarms and FoM, quantity and allocation disagreement, and OA, Kappa, precision, recall and F1, multiresolution agreement (30, 90 and 150 m), results by zone, and one sensitivity test: with and without the western junction.
- **Outputs:** `Drivers/Safaga_roads_2025.tif`, and `Model/Safaga_Growth_2014_2025.tif`, and `Model/Safaga_ValidDomain_2014_2025.tif`, and `Tables/32_*.csv`.
- **Original result:** FoM = 0.217 (probability alone 0.168). **After Step 38:** 0.223 (0.191).

---

## Phase five: Recalibration and projections for 2035

### 33 — Recalibration on 2014–2025
`scripts/33_recalibration_2014_2025.py` — Same design as Steps 26 and 27, using drivers from 2014 and observed growth 2014–2025, after validation results were accepted. **Original result:** AUC = 0.846, and parameter combination N = 5, α = 0, ε = 0, FoM = 0.290. **After Step 38:** AUC = 0.863, same parameter combination, FoM = 0.287.

### 34 — Prediction for 2035 (business as usual)
`scripts/34_predicted_2035.py` — Start from the map for 2025 frozen, baseline drivers from 2025, and recalibrated model without retraining, linear demand over = rate 2014–2025 × 10 years. **Outputs:** `2035/Safaga_Urban_2035_Predicted.tif`, and `2035/Safaga_GrowthProbability_2025_2035.tif`, and `Tables/34_predicted_2035_summary.csv`. **Original demand:** 6,687 cells. **After Step 38:** 6,480 cells.

### 35 — Compact and planned growth scenarios
`scripts/35_scenarios_2035.py`

- **Common settings:** model, starting point, probability surface, demand, and tie-breaking rule.
- **Compact growth:** Each year prioritize cells with at least half their neighborhood built up, exclude roads from neighborhood effects.
- **Planned growth:** Exclude slopes above `T_s` for 2025 (8.08°), coastal setback 200 m (Article 73 of Environmental Law No. 4 for the year 1994), and wadi and flood corridors from MERIT Hydro (contributing area ≥ 1 km² or HAND ≤ 5 m).
- **Outputs:** `2035/Safaga_Urban_2035_Compact.tif`, and `_Planned.tif`, and `Model/Safaga_Constraints_Planned_2035.tif`, and `Tables/35_scenarios_2035.csv`.

---

## Phase six: Finalization and review

### 36 — Final products and summary table
`scripts/36_final_products.py` — Verify each final map against the grid, copy byte for byte (SHA-256) to `Final_Products/` include color tables for ArcGIS Pro, and build `Tables/Final_Summary.xlsx` from existing results without new estimates.

### 37 — Intra-observer consistency
`scripts/37_intrarater_2003.py` — Blind relabeling of eleven sampled points (Step 10b) calculate agreement. **Result:** 9 of 11 (81.8%). Kappa is uninformative because every initial label was N.

### 38 — Terrain rule and rerun of Steps 24–35
`scripts/38_terrain_rule_revision.py`

- **Rationale:** Visual inspection of the chapter figures revealed scattered cells classified as built-up in all three years on dark rocky slopes west and southwest of the city, and on low hills to the northwest, with no corresponding buildings.
- **Rule:** Treat built-up cells (and road cells) inside the terrain mask as commission errors throughout analysis and modeling, leave frozen maps, road layers and the civilian zone unchanged.
- **Mask:**
  - Mountain massifs: slope > `T_s` for 2025 (8.075°), then morphological closing with a window of 5 × 5 (150 m), fill holes, retain components of at least 0.5 km² (26.76 km²).
  - Hills: two rectangles based on visual interpretation and field knowledge (4.03 km²), because the model SRTM cannot distinguish them.
- **Implementation:** A version in NumPy / SciPy / scikit-learn of Steps 24–35, reproduces the original results cell for cell with an empty mask (option `--check`).
- **Outputs:** `Revision_TerrainRule/` (Mask, growth layers, predictions, and scenarios for 2035, and `38_terrain_rule_numbers.json`, and `38_terrain_rule_summary.csv`).
- **Disclosure:** The rule was added after validating the prediction for 2025. Parameters were fixed once by visual comparison without tuning to accuracy metrics.

### Figures and output layers
`thesis_figures/` — Chapter figure scripts 3–12 (reproduce chapter images v3 pixel for pixel), and layers for ArcGIS Pro, and update Figure 1. Details in [Figures and layers for ArcGIS Pro](10_figures.md).

---

## Phase seven: Output revisions, and 2045, and physical drivers (October–November 2026)

### 39–40b — Ring road and desert road rules
`39_ring_road_rule.py`, `40_desert_roads_rule.py`, `40b_desert_roads_sensitivity.py` — Test rules for falsely classified built-up cells on ring and desert roads. Excluded from chapter estimates, results stored in `Revision_RingRoad/` and `Revision_DesertRoads/` for documentation.

### 41–44 — Display layer cleanup in ArcGIS Pro (arcpy)
- `41_arcgis_pro_cleanup.py` and `43_arcgis_pro_all_in_one.py` and `44_arcgis_pro_one_year_per_map.py`: Scripts running **within ArcGIS Pro** (window Python, or `propy.bat`) using libraries `arcpy` and NumPy and SciPy, read display layers, remove false positives west of the road, on the ring road and at isolated locations (connected components < 15 cells at a distance of > 150 m), thin southern growth on bright sabkhas, write new copies and add them to the active map. no files overwritten.
- `41_west_of_road_cleanup.py` standalone Python implementation of the same rules, and `42_arcgis_pro_consistency.py` Check layer consistency across years.
- These rules apply **to display only** and leave chapter estimates unchanged. Protection boxes (northwestern facility) are read from the local file `local/restricted_area.json` (key `protect_boxes_km`).

### 45–51 — Final figures
Scripts generate English chapter figures with north arrows (`45`–`51`), using cached outputs in `Revision_Cleanup/`.

### 52–54 — Reclassification project (future work)
Full imagery inventory (R1), true-color composites (R2), and stratified training points (R3a) with keys in `Revision_Reclassification/`. excluded from thesis results.

### 55–62 — Initial 2045 projection and figures
`55_predicted_2045.py` (preregistered in `2045/preregistration_2045.md`) followed by figures for 2035 and 2045 and the workflow diagram based on Step 38 (`56`–`62`, including `59_chain38_cache.py`). superseded by results from Step 63.

### 63a — Transfer lithology to the reference grid
`63a_geology_from_ch2_map.py` — Georeference the Chapter 2 lithological map (`Revision_TerrainDrivers/source/Fig_2-2_rock_units.png`) using graticule ticks (33°40′–34°00′ east, and 26°50′–26°25′ north), convert each cell center from UTM to longitude and latitude (Snyder, 1987), assign the closest legend color. **Check:** share of cells falling at sea 41.5% at a distance of 0–60 m from the study boundary, then 0.6% at a distance of 150–300 m, resulting offset ≲ 150 m. **Outputs:** `Drivers/geology_units.tif` (excluded), and `63a_geology_units.csv`, and `63a_georef_check.txt`.

### 63 — Terrain and geology drivers: Models M0, M1 and M2
`63_terrain_drivers_chain.py` — based on Step 38 unchanged:
- **M0:** five drivers (distance to built-up land, roads, coast, port, slope).
- **M1:** M0 + elevation (SRTM) + TPI using a window of 11 × 11 (330 m) + distance to wadi corridors (MERIT Hydro).
- **M2:** M1 + four binary lithology indicators: G1 coastal deposits, and G2 wadi deposits, and G3 sedimentary rocks, and G4 basement rocks.
- **Rules:** Exclude a new driver if pairwise correlation reaches |ρ| ≥ 0.90 (maximum 0.88, no exclusions), choose the candidate with the highest FoM for the prediction of 2025 if it exceeds M0 (0.2234) — **selected M2 (0.2285)**.
- **Outputs:** `63_numbers_M0/M1/M2.json`, and `63_driver_correlations_M2.csv`, and `63_adopted.txt`, and `63_run_log.txt`, and model maps (excluded).

### 64 — Chapter figures
`64_figures_terrain_drivers.py` — workflow diagram, and physical drivers, probability and prediction, and validation, importance, and scenarios (full study area and city detail), and change in area 2003–2045. copies in `docs/figures/ch5/`.

### 65 — Projection sensitivity to demand definition
`65_net_demand_sensitivity.py` — Repeat projections for 2035 and 2045 under net demand (3,411 cells per decade) instead of gross demand (6,480). **Result:** 18.04 and 21.11 km² instead of 20.81 and 26.64 km². `Revision_TerrainDrivers/65_net_demand_sensitivity.json`.

### 66 — Output package for ArcGIS Pro
`66_arcgis_package.py` — layers GeoTIFF for each figure with color files `.clr`, map frames as shapefiles, backgrounds, chart data, and guide `Revision_TerrainDrivers/README_ArcGIS_template.md`. No layer displays the internal mask.

</div>
