# Pre-registration — Step 55: chained 2045 scenarios (RF-CA)

Date: 2026-11-14 (author's request). Written **before** `scripts/55_predicted_2045.py` was run and before any
2045 result existed. Reporting only: no parameter, threshold, constraint, demand or map is changed after the
results are seen. Nothing existing is modified (new script, new folder `2045/`).

## Base chain
The 2035 scenarios of the terrain-rule chain (Step 38, `scripts/38_terrain_rule_revision.py`; the chain used in
chapter v5, scenario table: demand 6,480 px, civilian urban 2035 = 20.81 km2 in all scenarios). Not the original
Steps 34-35 (demand 6,687) and not the ring-road chain of Step 39 (N 7, demand 5,248).

Start maps (SHA-256 recorded before the run; the script stops if any differs):

| Scenario | File | SHA-256 |
|---|---|---|
| BAU | `Revision_TerrainRule/Safaga_Urban_2035_BAU_terrain.tif` | 5b55ccf0bb6427b13418a5163185d23309267fe8cb652bf7812e47dd5cbc2ef9 |
| Compact | `Revision_TerrainRule/Safaga_Urban_2035_Compact_terrain.tif` | 2bea47ffb92688ffc2ee5077b1323ff343c8bc17ebe30e236d99e794771c6a5d |
| Planned | `Revision_TerrainRule/Safaga_Urban_2035_Planned_terrain.tif` | a3bbb97ed2de167fbcae50771025a3a0f2539fc3095d6788c77773fddaecc26d |

Reproduction check (before any 2045 allocation): the Step 38 chain is re-run with the terrain mask
(`s38.run`) and must reproduce all 7 Step 38 rasters pixel-identically (growth 2003-2014 and 2014-2025,
predicted 2025 RF-CA and P_RF only, 2035 BAU / Compact / Planned), with the recalibration selection
(N, alpha, epsilon) = (5, 0.0, 0.0) and demand 2025-2035 = 6,480 px. Otherwise STOP, nothing is written.

## Decision rules
1. **Chained prediction**: one 10-year step 2035 -> 2045 (10 annual iterations), starting from the simulated
   2035 map of EACH scenario (BAU -> BAU 2045, Compact -> Compact 2045, Planned -> Planned 2045).
2. **No new calibration**: the recalibrated 2014-2025 RF of Step 38 (same samples, RF 700 trees, min leaf 2,
   70% per tree, sqrt features, seed 42; refitted inside the reproduced chain, not retrained on new data) and
   the CA parameters selected on 2014-2025: N = 5 (5 x 5 window, centre excluded), alpha = 0, epsilon = 0.
   Allocation = Step 35 `allocate35` (top-k by TP = P_RF x Omega x 2; ties by pixel index).
3. **Demand**: 6,480 px = 648 px/yr x 10 (648.0 = 7,128 px observed civilian growth 2014-2025 in the
   terrain-rule chain / 11 yr; BAU linear rate), the same in all three scenarios; k_t = round(6480 t/10) -
   round(6480 (t-1)/10) = 648 every year.
4. **Dynamic drivers, recomputed per scenario from its 2035 map**:
   dist_urban_2035 = Euclidean distance (m) to the civilian urban cells of that scenario's 2035 map (Step 25
   definition, float32 round trip as in Step 38); the neighbourhood effect Omega is recomputed every year from
   the current simulated map (as in every earlier step).
   **Static drivers unchanged**: dist_coast, slope, dist_port (Step 25 files).
   dist_roads stays in the 2025 state (R25 after the terrain rule): no road layer is observed after 2025 and
   the simulated maps are not passed through the road rule (the road rule describes observed linear features,
   not simulated cells). Recorded as a limitation.
5. **Eligibility (same constraints per scenario as 2035)**: civilian (restricted special-use area excluded)
   AND not urban in that scenario's 2035 map AND not water (2025 composite, Step 29c thresholds; the latest
   observation).
   - BAU: base eligibility.
   - Compact: base eligibility; each year cells with neighbourhood urban share >= 0.5 first (infill priority);
     R25 road cells excluded from the neighbourhood source.
   - Planned: base eligibility minus slope > T_s 2025 (8.075 deg), minus 200 m coastal setback (dist_coast
     <= 200 m), minus the MERIT Hydro wadi / flood screening zone (bit 4 of
     `Model/Safaga_Constraints_Planned_2035.tif`: upstream area >= 1 km2 OR HAND <= 5 m).
6. **Insufficient land rule**: if any scenario has fewer eligible cells than 6,480, the script STOPS and
   reports the shortfall; the demand is NOT reduced and no constraint is relaxed (a decision for the author).
   Cells allocated with TP <= 0 (no urban neighbour, epsilon = 0) are counted and reported, not prevented.

## Indicators (per scenario, 2045; same as the 2035 scenario table)
- Urban 2045 total and civilian (km2 = px x 900 m2), civilian by zone South / City / North-resorts
  (northing < 2956 / 2956-2962 / >= 2962 km).
- Overlap with BAU growth (%): |new_s AND new_BAU| / |new_s| for the 2035-2045 step (primary); also for the
  cumulative 2025-2045 growth (secondary, because the 2035 starts differ).
- 2035-2045 growth inside the wadi / flood zone, inside the 200 m setback, on slope > 8.075 deg (px and km2).
- New patches: 8-connected components of the 2035-2045 growth; count and mean size (px).
- Infill share (%): growth cells whose 5 x 5 neighbourhood urban share in the 2035 start map (R25 excluded)
  is >= 0.5 (Step 35 definition).
- Distance of the growth to civilian urban 2035 (that scenario): p90 and maximum (m).
- Extrapolation: share (%) of the eligible cells (2035 state) whose value lies outside [min, max] of the RF
  training samples, for each of the 5 drivers.
- Eligible land before / after the 2045 step (px and km2); reported for all scenarios, Planned highlighted.

## Outputs (`2045/`)
- `Safaga_Urban_2045_{BAU,Compact,Planned}.tif` — uint8, 1 urban / 0 non-urban / 255 outside the AOI.
- `Safaga_GrowthProbability_2035_2045_{BAU,Compact,Planned}.tif` — float32 P_RF in the 2035 state, -9999 outside.
- `55_scenarios_2045.csv` (UTF-8 with BOM), `55_run_log.txt`.
All rasters on the master grid (`Model/grid_config.json`) with the automatic grid check (CLAUDE.md).

## Interpretation and limitations (fixed now)
- 2045 is a chained what-if projection, not a validated forecast: the only validation is 2025 (FoM 0.223 in
  this chain, one 11-year step); errors of the simulated 2035 map propagate into 2045.
- Drivers in the 2035 state are partly outside the 2014-2025 training range (reported as extrapolation).
- Roads (R25), water (2025) and constraints are held at their 2025 / 2035 definitions.
- Built on the terrain-rule chain of the original (pre-reclassification) maps; once the reclassified maps
  (Revision_Reclassification) are approved, this step must be re-run on them.
