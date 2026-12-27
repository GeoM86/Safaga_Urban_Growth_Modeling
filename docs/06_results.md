<div dir="ltr">

# Key results

[Explore the maps](https://geom86.github.io/Safaga_Urban_Growth_Modeling/) · [Check the published numbers](../explorer/README.md)

The original forecast preceded the 2025 imagery. M2 was subsequently selected using the 2025 comparison. Its score is not an independent estimate of performance on an unseen period.

These figures correspond to chapter version v3 (after the terrain rule, Step 38), except entries labeled "original". Area = cell count × 0.0009 km². Complete numerical results: `Revision_TerrainRule/38_terrain_rule_numbers.json`.

> **Figures currently adopted in the thesis** come from model M2 with terrain and geology (Step 63): see [section 9](#9-adopted-results-with-terrain-and-geology-step-63) and `Revision_TerrainDrivers/63_numbers_M2.json`. Built-up maps and observed growth estimates (sections 1–4) remain unchanged.

## 1. Built-up map accuracy (spatial cross-validation, unaffected by the terrain rule)

| Metric | 2003 | 2014 | 2025 |
|---|---|---|---|
| Evaluation sample count | 437 | 446 | 486 |
| Overall accuracy OA | 0.847 ± 0.069 | 0.848 ± 0.058 | 0.824 ± 0.070 |
| Kappa coefficient | 0.657 ± 0.165 | 0.666 ± 0.115 | 0.636 ± 0.140 |
| F1 for built-up land | 0.771 ± 0.117 | 0.776 ± 0.078 | 0.783 ± 0.078 |
| IoU for built-up land | 0.639 ± 0.151 | 0.639 ± 0.101 | 0.648 ± 0.099 |

Spatial validation supports model selection, and does not provide unbiased map accuracy estimates.

## 2. Built-up area (km²)

| Measure | 2003 | 2014 | 2025 |
|---|---|---|---|
| Total built-up area (frozen maps) | 11.85 | 15.94 | 17.18 |
| Civilian built-up area in frozen maps | 10.78 | 12.68 | 15.42 |
| of which false positives on mountains and hills | 0.57 | 1.08 | 0.44 |
| **Adopted civilian built-up area** | **10.22** | **11.60** | **14.98** |
| South | 1.80 | 1.72 | 2.15 |
| City | 6.59 | 6.87 | 9.68 |
| North and resorts | 1.83 | 3.01 | 3.14 |

Terrain mask 30.79 km² (Mountain massifs 26.76, and hills 4.03).

## 3. Urban growth

| Component | 2003–2014 | 2014–2025 |
|---|---|---|
| Net change | +1.38 km² (+13.5%) | +3.38 km² (+29.1%) |
| New cells | 5.14 | 6.71 |
| Excluded cells (roads, and water in the second period) | 0.40 | 0.29 |
| **Adopted growth** | **4.74 km² (5,265 cells)** | **6.42 km² (7,128 cells)** |
| Annual rate | 0.43 km² (478.6 cells) | 0.58 km² (648.0 cells) |
| Inconsistent cells | 3.76 | 3.33 |

- Calibration domain 85.88 km² (growth 5.52% of which), apparent acceleration approximately 35%.
- Western junction: 1,223 cells (1.10 km²) of second-period growth, excluding this area brings growth to 5,905 cells (5.31 km²) and acceleration to approximately 12% only.
- Growth by zone (South / City / North): first period 14.1% / 46.9% / 39.1%, second period 17.4% / 62.3% / 20.2%.
- Leapfrog growth (no built-up land within a window of 3 × 3 / 5 × 5 / 7 × 7): first period 17.2% / 10.2% / 8.6%, second period 23.4% / 13.5% / 11.7%.

## 4. Growth drivers (Permutation importance: decrease in AUC)

| Driver | 2003–2014 | 2014–2025 |
|---|---|---|
| distance to built-up land | 0.165 ± 0.027 | 0.124 ± 0.021 |
| slope | 0.032 | 0.053 ± 0.014 |
| Distance to port | 0.017 | 0.032 |
| Distance to coast | 0.019 | 0.017 |
| Distance to roads | 0.010 ± 0.006 | 0.011 |
| AUC for model | 0.831 ± 0.024 | 0.863 ± 0.022 |

Highest Spearman correlation among retained drivers 0.77 (built-up and road distances), Correlation between city-center and port distances 0.971 (reason for excluding the former), both computed by `thesis_figures/driver_correlations.py`.

## 5. Cellular automata calibration 2003–2014 (mean FoM)

| neighborhood | α = 0 | α = 0.5 | α = 1 |
|---|---|---|---|
| 3 × 3 | 0.2866 | 0.2827 | 0.2679 |
| 5 × 5 | 0.2866 | 0.2834 | 0.2772 |
| 7 × 7 | 0.2834 | 0.2826 | 0.2778 |

- Selected 3 × 3 deterministic (tied with 5 × 5 at four decimal places), 2,332 hits, and 2,933 misses, and 2,873 false alarms.
- ε = 0.1 produced results identical to ε = 0 across all combinations.
- Probability alone: FoM = 0.305 in-sample (higher than the CA model).
- Regional demand: decrease of 0.0041 (from 0.2866 to 0.2825), so pooled demand was retained.

## 6. Validating the prediction for 2025

| Metric | RF–CA | probability alone | no change |
|---|---|---|---|
| Predicted growth within domain (cells) | 5,221 | 5,198 | 0 |
| Hits / Misses / false alarms | 2,255 / 4,873 / 2,966 | 1,981 / 5,147 / 3,217 | 0 / 7,128 / 0 |
| **FoM** | **0.223** | 0.191 | 0.000 |
| F1 for growth | 0.365 | 0.321 | 0.000 |
| Overall accuracy OA | 0.917 | 0.911 | 0.924 |
| Kappa | 0.322 | 0.275 | 0.000 |
| quantity disagreement / Allocation (%) | 2.03 / 6.31 | 2.05 / 6.85 | 7.59 / 0.00 |
| FoM excluding the western junction | 0.245 | 0.205 | 0.000 |

- Evaluation domain 93,962 cells, and observed growth 7,128 cells (7.6%).
- Multiresolution agreement for model RF–CA: 91.66% and 92.13% and 92.56% at 30, 90 and 150 m, versus 92.41% null model, placing the resolution of agreement between 90 and 150 m.
- By zone (FoM for model RF–CA / probability alone): South 0.213 / 0.166, City 0.254 / 0.227, City excluding the junction 0.304 / 0.263, and North 0.161 / 0.125.

## 7. Recalibration and projections for 2035

- Recalibration (2014–2025): AUC = 0.863 ± 0.022, and F1 = 0.797 ± 0.032, selected combination 5 × 5 deterministic with score FoM = 0.287 (probability alone 0.340 in-sample).
- Demand 2025–2035: 6,480 cells (5.83 km²), potential overestimate of up to approximately 1,112 cells due to the western junction.

| Metric | business as usual | Compact growth | Planned growth |
|---|---|---|---|
| civilian built-up area 2035 (km²) | 20.81 | 20.81 | 20.81 |
| South / City / North (km²) | 3.04 / 13.38 / 4.39 | 3.09 / 13.35 / 4.37 | 3.14 / 13.61 / 4.06 |
| Overlap with business-as-usual growth (%) | 100.0 | 88.9 | 59.5 |
| Growth in wadi and flood corridors (cells / km²) | 2,454 / 2.21 | 2,573 / 2.32 | 0 / 0.00 |
| Growth in coastal setback 200 m (cells / km²) | 538 / 0.48 | 621 / 0.56 | 0 / 0.00 |
| Growth on slopes > 8.08° (cells) | 17 | 34 | 0 |
| Distance from built-up land in 2025: percentile 90 / Maximum (m) | 42 / 95 | 42 / 95 | 60 / 175 |
| New patch count (Mean patch size) | 638 (10.2) | 616 (10.5) | 374 (17.3) |
| Growth in infill cells (%) | 43.3 | 45.2 | 24.6 |
| Eligible cells | 90,520 | 90,520 | 40,970 |

## 8. Comparison with pre-terrain-rule results

| Item | Original | After rule |
|---|---|---|
| civilian built-up area 2003 / 2014 / 2025 (km²) | 10.78 / 12.68 / 15.42 | 10.22 / 11.60 / 14.98 |
| growth 2003–2014 / 2014–2025 (cells) | 6,125 / 7,356 | 5,265 / 7,128 |
| AUC for both periods | 0.790 / 0.846 | 0.831 / 0.863 |
| Most important driver 2014–2025 | slope | distance to built-up land |
| FoM Calibration (probability alone) | 0.272 (0.274) | 0.287 (0.305) |
| FoM Validation (probability alone) | 0.217 (0.168) | 0.223 (0.191) |
| quantity disagreement / Allocation (%) | 1.40 / 7.92 | 2.03 / 6.31 |
| Resolution of agreement | greater than 150 m | between 90 and 150 m |
| demand 2025–2035 (cells) | 6,687 | 6,480 |
| civilian built-up area 2035 (km²) | 21.43 | 20.81 |

## 9. Adopted results with terrain and geology (Step 63)

| Metric | M0 (5 drivers) | M1 (+ Terrain) | M2 (+ geology) — selected |
|---|---|---|---|
| FoM Validation 2025 | 0.2234 | 0.2253 | **0.2285** |
| FoM Validation excluding the western junction | 0.2448 | 0.2488 | 0.2588 |

**Model M2:** AUC for calibration 0.833 ± 0.018 (neighborhood 7 × 7, α = 0, ε = 0, FoM = 0.2855), recalibration AUC 0.873 ± 0.017 (neighborhood 5 × 5, FoM = 0.2907), validation for 2025: 2,301 hits, and 4,827 misses, and 2,943 false alarms, quantity disagreement 2.01% and allocation disagreement 6.26%, probability alone FoM = 0.200.

| Projection | gross demand | Net demand (sensitivity) |
|---|---|---|
| civilian built-up area 2035 | 20.81 km² | 18.04 km² |
| civilian built-up area 2045 | 26.64 km² | 21.11 km² |
| South 2045 (business as usual) | 3.74 km² | 3.12 km² |

- 91.8% of civilian built-up land in 2025 lies on coastal and wadi deposits (G1 + G2), which cover 60.3% of the study area.
- Approximately 38% of business-as-usual growth per decade falls within wadi and flood corridors.

</div>
