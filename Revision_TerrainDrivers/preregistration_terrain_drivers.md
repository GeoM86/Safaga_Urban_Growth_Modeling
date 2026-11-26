# Pre-registration — Step 63: terrain (and geology) drivers in the RF-CA chain, 2035 and 2045

Date: 2026-11-25 (author's request, Chapter 5 revision for Google Colab). Written **before**
`scripts/63_terrain_drivers_chain.py` was run and before any result with the new drivers existed.
Nothing existing is modified (new folder `Revision_TerrainDrivers/`).

## Reproducibility check done first (2026-11-25)
The Step 38 chain (`s38.run` with the terrain mask) was re-run on Linux (Python 3, scikit-learn 1.9.1,
numpy 2.5.3, scipy 1.18.1; the original run used Windows / Anaconda, Python 3.14) and reproduced all 7
Step 38 rasters pixel-identically (growth 2003-2014 and 2014-2025, predicted 2025 RF-CA and P_RF only,
2035 BAU / Compact / Planned). Conclusion recorded for the thesis: moving the computation to Google Colab
does not by itself change the results; only the new drivers do.

## Candidate models
- **M0** = the thesis model of Step 38 (drivers: dist_urban, dist_roads, dist_coast, slope, dist_port).
- **M1** = M0 + three terrain drivers (Chapter 1 topography):
  1. `elevation` — SRTM GL1 v3 elevation (m), the Elevation band of `2003/Safaga_feat2003.tif` (same DEM as slope).
  2. `tpi` — topographic position index = elevation minus the mean elevation of the 11 x 11 window (330 m;
     AOI cells only), negative on wadi floors and depressions, positive on ridges and hills. Window fixed now,
     not tuned.
  3. `dist_wadi` — Euclidean distance (m) to the MERIT Hydro wadi / flood screening zone (bit 4 of
     `Model/Safaga_Constraints_Planned_2035.tif`: upstream area >= 1 km2 OR HAND <= 5 m); 0 inside the zone.
- **M2** = M1 + `geology` (lithological unit from the Chapter 1 geological map, digitised onto the master grid;
  one-hot coded). Run only when the Chapter 1 map is available; same rules.
All new drivers are static (terrain and geology do not change over 2003-2045), so there is no leakage.

## Collinearity rule
Spearman rho is computed on the 2003-2014 RF samples. A new driver is dropped (and the drop reported) if
|rho| >= 0.90 with any driver already in the model, checked in the order elevation, tpi, dist_wadi, geology
(the Step 26 precedent dropped dist_centre at rho 0.97).

## Everything else unchanged (identical to Step 38)
Growth definitions, terrain mask, road rule, civilian domain, sample selection (positions only, seed 42; the
samples are identical across models), RF settings (700 trees, min leaf 2, 70% per tree, sqrt features, seed 42),
spatial 5-fold CV on 1-km blocks, the CA grid N {3, 5, 7} x alpha {0, 0.5, 1} x epsilon {0, 0.1} with the same
selection and tie rules on 2003-2014, demand 5,265 px for 2014-2025, validation domain and metrics of Step 32.

## Adoption rule (author's choice, 2026-11-25; POST-VALIDATION — disclosed in the thesis)
A candidate is adopted as the thesis model if its 2025 validation FoM (RF-CA, full domain, 4 decimals) is
higher than M0's 0.2234. If M1 and M2 both pass, the higher FoM is adopted. Otherwise M0 stays the thesis model
and the candidates are reported as a sensitivity analysis. Because the selection uses the 2025 validation, the
adopted model's 2025 FoM is no longer a strictly independent estimate; this is stated in the chapter, and the
without-junction FoM, the quantity / allocation disagreement and the multi-resolution agreement are reported for
all models.

## Projections (adopted model)
- Recalibration on 2014-2025 with the adopted driver set (Step 33 design; CA grid re-selected).
- **2035**: BAU, Compact, Planned exactly as Step 35 (demand 6,480 px = 648 px/yr x 10).
- **2045**: one chained 10-year step from each scenario's 2035 map, exactly as Step 55 (no new calibration;
  demand 6,480 px; dist_urban from the scenario's 2035 map; dist_roads R25; static drivers unchanged;
  same constraints; insufficient-land rule: stop and report, never relax).
- Indicators: the Step 35 / Step 55 lists; extrapolation shares for every driver.

## Amendment A (2026-11-25, after the geology raster was built and BEFORE any M2 run)
Source of the geology driver: thesis Chapter 2, Figure 2-2 (rock units; the author's classification based on
Conoco / EGPC 1987, 1:500,000), resampled onto the master grid by `scripts/63a_geology_from_ch2_map.py`
(georeferenced from its graticule; misregistration within ~150 m by the coastline check, `63a_georef_check.txt`).
Before M2 is run the coding is fixed as follows (no alternative coding will be tried):
1. The 11 units are merged into 4 lithological groups that differ in their meaning for building (Chapter 2,
   section 2-d): G1 Quaternary coastal deposits and sabkha (unit 1); G2 wadi deposits (unit 2); G3 Tertiary and
   Upper Cretaceous sedimentary rocks (units 3, 4, 5); G4 Precambrian basement (units 6-11). Reason: units 4, 7, 10
   and 11 each cover < 0.2% of the AOI and would only add noise; the groups follow the three-zone reading of
   Chapter 2 (basement / phosphate-bearing sedimentary succession / recent deposits) with wadi deposits kept apart
   because of the flood role.
2. Cells outside the extent of Figure 2-2 (north of the cordon boundary, 12.7% of the AOI) take the group of the
   nearest mapped cell (Euclidean). Reason: a separate "unknown" class would act as a location proxy. Recorded as a
   limitation.
3. Coding: one-hot of the 4 groups (G1-G4) appended to the M1 drivers. The collinearity rule applies to each column.

## Amendment B (2026-11-25, AFTER the projections were seen) - demand sensitivity, main results unchanged
The author noted that the projected growth of the South zone looks large against its observed net change. Diagnosis:
the South's share of projected growth (16.2% of 2025-2035) matches its observed gross share (17.4%) and its 2025 stock
share (14.4%); the model under-predicted the South in the 2025 validation (966 vs 1,243 px); M2 raised the South only
slightly vs M0 (3.65 -> 3.74 km2 in 2045). The cause is the demand definition: gross growth (648 px/yr) is about twice
the net civilian change 2014-2025 (341 px/yr). Decision (author): gross demand stays the MAIN definition (it is the
definition used in calibration and in the 2025 validation); Step 65 reports a sensitivity with net-change demand
(3,411 px / decade): civilian 18.04 km2 (2035) and 21.11 km2 (2045). No zone-specific demand (Step 27b rule).
