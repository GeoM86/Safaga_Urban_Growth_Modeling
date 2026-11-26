# Revision 2026-10-19 — Ring-road rule (Step 39)

## Why
Visual review (author, 2026-10-19): the frozen maps show urban pixels around the ring road west of the main junction
(2014: scattered pixels and road lines; 2025: a compact ~1.4 km2 patch), where imagery and local knowledge show an
empty desert plain.

## Rule (author, 2026-10-19 — POST-HOC, after the 2025 validation and after the terrain rule of Step 38; disclose in the thesis)
Urban pixels of the frozen maps inside the ring-road box, and road-rule pixels inside it, are non-urban commission in
**every** analysis step (same logic as the terrain rule). Frozen maps, road layers and the civilian domain are not modified.

Box (pixel centres, EPSG:32636): **x 587.6–590.7 km, y 2958.8–2961.8 km** (8.20 km2 in the AOI, 2.35 km2 of it already in
the terrain mask; 5.85 km2 added). Buildings at the junction itself and east of x 590.7 km are untouched. Fixed once by
visual match with the 2025 composite and Esri World Imagery (display only); never tuned on an accuracy metric.
Mask used = massif | hills (Step 38) | ring-road box.

## Urban pixels removed (frozen map, civilian, after the terrain rule)
2003: 463 px (0.42 km2) · 2014: 448 px (0.40 km2) · 2025: 1,598 px (1.44 km2). Remaining in the box: 0 in all years.
Model output inside the box: observed growth 0, RF-CA predicted 2025 0, 2035 BAU 0 / Compact 0 / Planned 11 px.

## Main effects (original → terrain rule → terrain + ring-road rule) — see `39_ring_road_summary.csv`
| Item | Original | Terrain (38) | + Ring road (39) |
|---|---|---|---|
| Civilian urban 2003 / 2014 / 2025 (km2) | 10.78 / 12.68 / 15.42 | 10.22 / 11.60 / 14.98 | 9.80 / 11.20 / 13.54 |
| Growth 2003–2014 / 2014–2025 (px) | 6,125 / 7,356 | 5,265 / 7,128 | 4,978 / 5,773 |
| RF AUC 2003–2014 / 2014–2025 | 0.790 / 0.846 | 0.831 / 0.863 | 0.856 / 0.892 |
| CA selected (N, α, ε) FoM 2003–2014 | (3, 0, 0) 0.2720 | (3, 0, 0) 0.2866 | (7, 0.5, 0) 0.2860 |
| Validation 2025 FoM RF-CA / P_RF only | 0.217 / 0.168 | 0.223 / 0.191 | 0.254 / 0.189 |
| Quantity / allocation disagreement (%) | 1.40 / 7.92 | 2.03 / 6.31 | 0.86 / 5.90 |
| Recalibration (N, α, ε) FoM | (5, 0, 0) 0.2903 | (5, 0, 0) 0.2869 | (7, 0, 0) 0.3036 |
| Demand 2025–2035 (px) | 6,687 | 6,480 | 5,248 |
| 2035 civilian urban (km2) | 21.43 | 20.81 | 18.26 |

**Interpretation caveat.** The FoM rise is a consequence of removing a patch that the observed map had as "growth"
(1.1+ km2 of the 2014–2025 growth, mostly the known west-junction partial commission) and the matching false alarms —
not evidence of a better model. Report it as before / after, as for the terrain rule. The selected CA parameters
changed (N 3 → 7 in calibration, 5 → 7 in recalibration; calibration alpha 0.5 → stochastic, seed 42): the grid
differences are small (FoM 0.2860 vs P_RF only 0.2855). Null resolution: RF-CA agreement (93.24 / 93.56 / 93.83 %)
stays below the no-change null (93.89 %) at 30, 90 and 150 m, i.e. > 150 m as before.

## Files
- `scripts/39_ring_road_rule.py` — loads `scripts/38_terrain_rule_revision.py` as a module and runs its chain with the
  extended mask. `--check38` first re-runs the terrain-mask-only chain and compares it with the Step 38 rasters:
  **7 of 7 rasters identical (0 px differ)** on this machine (run 2026-10-19).
  Run: `C:/Users/DELL/anaconda3/python.exe scripts/39_ring_road_rule.py --check38`
- `Safaga_TerrainRingMask.tif` (1 massif, 2 hills, 3 ring-road box), `Safaga_Growth_*_ring.tif`,
  `Safaga_Predicted_2025_*_ring.tif`, `Safaga_Urban_2035_{BAU,Compact,Planned}_ring.tif`,
  `Safaga_Urban_{2003,2014,2025}_civilian_ring.tif` (frozen map minus mask, civilian domain).
- `39_ring_road_numbers.json` (all numbers), `39_ring_road_summary.csv` (three-column comparison),
  `39_ring_road_box_counts.csv`, `39_run_log.txt`, `39_figures_log.txt`.
- `figures/Fig03…Fig12` — chapter figures with the new numbers (same canvas sizes as `Thesis/Figures_v3_TerrainRule/`).
  Fig 4 also draws the box (red dash-dot) beside the terrain mask. `figure_code/` is the Step 38 figure code (from
  `Safaga_Urban_Growth_Modeling_GitHub/thesis_figures`) with a new `_chain.py`, Fig 4/6/9 notes, the Fig 10 axis range
  and Edge-headless rendering of the Arabic charts instead of Playwright (pixel check against the existing Fig 3: 0.3 %
  of pixels differ by > 40 grey levels, text anti-aliasing only).
- Not regenerated: Fig 1 (flowchart text), Fig 2 and the ArcGIS layers; the chapter text/tables still carry the Step 38 numbers.
