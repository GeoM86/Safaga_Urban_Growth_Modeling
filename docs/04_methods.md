<div dir="ltr">

# Methods and equations

## 1. Image preprocessing

- **Surface reflectance:** `ρ = DN × 0.0000275 − 0.2` (products Landsat Collection 2, Level 2).
- **Masking:** QA_PIXEL bit 1 (dilated cloud) and 3 (cloud) and 4 (cloud shadow), and QA_RADSAT ≠ 0, require valid values in all six bands. The cirrus bit was omitted for OLI to maintain consistency with TM.
- **Seasonal window:** Search for imagery from 2003 across the full year, all imagery from TM was available between 23 June and 13 October. The two search windows for 2014 and 2025 were therefore limited to 1 June to 31 October, restricting imagery across years to June–October (consistent illumination and land cover seasonality).
- **One observation per date:** Mosaic each date, prioritizing the scene with greatest coverage, then compute per-cell medians.
- **Band harmonization:** Band names for OLI (B2–B7) were mapped back to TM (SR_B1 … SR_B7) without inter-sensor conversion coefficients, because each year has independent training samples and a separate classifier.

## 2. Spectral indices

| Metric | Equation (using standardized band names) | Reference |
|---|---|---|
| NDVI | (SR_B4 − SR_B3) / (SR_B4 + SR_B3) | Rouse et al. (1974) |
| NDBI | (SR_B5 − SR_B4) / (SR_B5 + SR_B4) | Zha et al. (2003) |
| MNDWI | (SR_B2 − SR_B5) / (SR_B2 + SR_B5) | Xu (2006) |
| BSI | ((SR_B5 + SR_B3) − (SR_B4 + SR_B1)) / ((SR_B5 + SR_B3) + (SR_B4 + SR_B1)) | Rikimaru et al. (2002) |

slope (in degrees) from SRTM computed in the native projection and bilinearly resampled to the reference grid. Final classification stack: 6 bands + 4 metrics + slope = 11 predictors (Elevation excluded under the rule in Step 06).

## 3. Thresholds (calculated separately from each year's data)

| Threshold | Definition | 2003 | 2014 | 2025 |
|---|---|---|---|---|
| `T_ghsl` | Otsu threshold for the persistent built-up fraction in GHSL | 0.203 | 0.198 | 0.204 |
| `T_s` | 99th percentile of slope on persistent built-up cells (°) | 8.63 | 8.38 | 8.08 |
| `T_v` | maximum NDVI on bare slopes | 0.140 | 0.195 | 0.179 |
| `T_w` | maximum MNDWI on bare slopes | 0.103 | 0.048 | 0.037 |
| `E_sea` | maximum study-area water elevation from SRTM (m) | 5.95 | 7.45 | 7.45 |

Fixed values based on geometry: buffer of 15 m inside cells of GHSL (≥ Landsat registration error), distance of 100 m between non-built-up samples and any development, purity of 3 × 3 for gardens and water, spacing of 90 m between samples.

## 4. Built-up classification

- **Definition:** built-up land = constructed surfaces (buildings and paved surfaces), classify a cell as built-up when coverage exceeds 50% (majority rule for a cell of 30 m).
- **Classifier:** `ee.Classifier.smileRandomForest(numberOfTrees=700, minLeafPopulation=2, bagFraction=0.7, seed=42)`, majority voting without a probability threshold or subsequent spatial filter.
- **Balancing (A3b):** Randomly reduce non-built-up samples to match the built-up count, allocated proportionally across strata (largest remainder, at least one sample per stratum).
- **Spatial validation:** Group samples into blocks of 1 km², assign blocks to five folds (`StratifiedGroupKFold`, seed 42), predict each fold using a model trained on the other four, metrics:
  - `Precision = TP / (TP + FP)`, `Recall = TP / (TP + FN)`, `F1 = 2PR / (P + R)`, `IoU = TP / (TP + FP + FN)`, and OA, and Kappa.
- **Area:** cell count × 900 m ².

## 5. Analysis rules

- **Urban persistence:** Treat cells built up at the first date as built up at the second, Cells mapped as built-up only at the first date indicate classification inconsistency, exclude them from calibration and validation.
- **Desert roads:** `R_t = U_t ∧ ¬opening₃ₓ₃(U_t) ∧ (component bounding box diagonal ≥ 300 m) ∧ (built-up share within a window of 7 × 7 ≤ 0.30)`.
- **Civilian zone:** exclude the special-use area (internal mask withheld from display).
- **Terrain (Step 38):** `M = massif ∪ hills`, where `massif = size≥0.5 km²(fill(closing₅ₓ₅(slope > T_s,2025)))`, and hills two visually delineated rectangles, and `U_t := F_t ∧ ¬M` and `R_t := R_t ∧ ¬M`, where F frozen map.
- **Growth:** `G(t1→t2) = U_t2 ∧ ¬U_t1 ∧ ¬R_t2` within the civilian zone.
- **Leapfrog growth:** share of growth cells without any built-up neighbor (at the start of the period) within a window of 3 × 3 or 5 × 5 or 7 × 7 around them.

## 6. Growth probability model (RF)

- **Drivers (using baseline conditions only):** distance to civilian built-up land, distance to roads, distance to the coast, slope, and distance to the main port.
- **Samples:** all spatially thinned growth cells (90 m) and an equal random sample of thinned non-growth cells (seed 42).
- **model:** `RandomForestClassifier(n_estimators=700, min_samples_leaf=2, max_samples=0.7, bootstrap=True, max_features="sqrt", random_state=42)`.
- **Evaluation:** five-fold spatial validation using blocks of 1 km², AUC as the primary metric, and F1 at 0.5, and permutation importance (decrease in AUC, ten repetitions) on held-out folds.
- Class balancing inflates absolute probability estimates, but allocation is unaffected because the CA uses ranks.

## 7. Cellular automata model (CA)

Transition potential of each eligible cell i:

`TP_i = P_i × Ω′_i × C_i × V_i`

- `P_i`: RF growth probability.
- `Ω_i`: share of built-up cells in a window of N × N around the cell (excluding the focal cell, with equal weights), and `Ω′ = max(Ω, ε)`.
- `C_i`: Constraints (special-use area, and water, existing built-up land) = 0 or 1.
- `V_i = 1 + (−ln γ)^α`, where γ is a random number in (0, 1], when α = 0 randomness has no effect.

Each year convert cells with the highest `TP` until annual demand is met `k_t = round(D·t/T) − round(D·(t−1)/T)`, break ties by cell order, then update the map and neighborhood effects.

Calibration grid: N ∈ {3, 5, 7}, α ∈ {0, 0.5, 1}, ε ∈ {0, 0.1} (18 combinations), five simulations with seeds 42–46 at α > 0.

## 8. Validation metrics

- `FoM = H / (H + M + F)` (Pontius et al., 2008), where H denotes hits, M misses and F false alarms.
- Quantity disagreement `= |F − M| / N`, allocation disagreement `= 2·min(F, M) / N` (Pontius & Millones, 2011), where N is the number of cells in the evaluation domain.
- Multiresolution agreement (Pontius et al., 2004): `1 − Σ_blocks |obs − pred| / N` over blocks of 1 × 1 and 3 × 3 and 5 × 5 cells (30, 90 and 150 m), relative to the null model "no change". The resolution of agreement is the smallest scale at which the model outperforms the null model.

## 9. Demand and scenarios

- **Linear demand:** observed growth rate during the preceding period × number of simulation years, demand for 2025–2035 = `round(7,128 × 10 / 11)` = 6,480 cells.
- **Business as usual:** Allocate eligible land by transition potential.
- **Compact growth:** prioritize cells each year where `Ω ≥ 0.5`, exclude road cells from neighborhood contributions.
- **Planned growth:** exclude `slope > T_s(2025)`, distance to the sea ≤ 200 m, and wadi and flood corridors (UPA ≥ 1 km² or HAND ≤ 5 m) from MERIT Hydro.

</div>
