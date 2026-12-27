<div dir="ltr">

# Reproducing the results

For a public demonstration, [open the atlas](https://geom86.github.io/Safaga_Urban_Growth_Modeling/) or run `python explorer/check.py` from the repository root. These options use published outputs. The instructions below cover the full research workflow.

## 1. Requirements

- Python environment with the libraries listed in [Environment](02_environment.md).
- Google Earth Engine account and an enabled project (for imagery retrieval or classification in Earth Engine).
- Approximately 1 GB free space for generated files.
- Local file `local/restricted_area.json` for the special-use mask (available from the researcher), format: `{"boxes_utm36n": [[xmin, xmax, ymin, ymax], ...]}` with coordinates in EPSG:32636. This file is required by Steps 16 and 22–35 and 38 to calculate civilian totals, excluded from version control because the mask is internal.

## 2. General rules

- Run all scripts from the repository root: `python scripts/NN_name.py`.
- Scripts protect existing outputs with different contents. To deliberately regenerate an output add `--overwrite`. Exception for Step 36 (which recopies final products and rebuilds `Final_Summary.xlsx` from source files on every run) and the option `--score` in Step 37.
- Random seed 42 fixed, so reruns produce identical results.
- Researcher-supplied blind-review labels reside in `2003/labelling/` and `2014/labelling/` and `2025/labelling/`. Review sheet generators (10, 12, 21, 29e, 37) create blank label files if absent, and stop before overwriting completed files. **Warning:** option `--overwrite` with these scripts replaces completed label files with empty ones, back them up before using it.

## 3. Full execution order

| Order | Command | Requires Earth Engine |
|---|---|---|
| 1 | `python scripts/01_setup_grid.py` | Yes |
| 2 | `python scripts/02_landsat2003_inventory.py` | Yes |
| 3 | `python scripts/03_composite2003_features.py` | Yes |
| 4 | `python scripts/04_urban_seeds_2003.py` | Yes |
| 5 | `python scripts/05_samples_2003.py` | Yes |
| 6 | `python scripts/06_spatialcv_2003.py` | Yes |
| 7 | `python scripts/07_provisional_map_2003.py` | Yes |
| 8 | `python scripts/08_gravel_plain_samples_2003.py` | Yes |
| 9 | `python scripts/09_experiments_2003.py` | Yes |
| 10 | `python scripts/10_grey_plain_chips_2003.py` then `10b_grey_plain_intrarater_2003.py` | No |
| 11 | `python scripts/11_grey_plain_samples_2003.py` | Yes |
| 12 | `python scripts/12_east_strip_review_2003.py` | Yes |
| 13 | `python scripts/13_apply_review_2003.py` | Yes |
| 14 | `python scripts/14_final_2003.py` | Yes |
| 15 | `python scripts/15_oversampling_2003.py` | Yes |
| 16 | `python scripts/16_freeze_2003.py` | Yes |
| 17–23 | `17_landsat2014_inventory.py` … `23_freeze_2014.py` | Yes (except 21) |
| 24 | `python scripts/24_roads_growth_2003_2014.py` | No |
| 25 | `python scripts/25_drivers_2003.py` | Yes |
| 26–27b | `26_rf_growth_2003_2014.py`, `27_ca_calibration_2003_2014.py`, `27b_regional_demand_2003_2014.py` | No |
| 28 | `python scripts/28_predicted_2025.py` | Yes |
| 29a–31 | `29a` … `29e`, then `30_model_2025.py`, `31_freeze_2025.py` | Yes (except 29e and 31) |
| 32 | `python scripts/32_validation_2025.py` | No |
| 33–35 | `33_recalibration_2014_2025.py`, `34_predicted_2035.py`, `35_scenarios_2035.py` | 34 and 35 |
| 36 | `python scripts/36_final_products.py` | No |
| 37 | `python scripts/37_intrarater_2003.py --score` | No |
| 38 | `python scripts/38_terrain_rule_revision.py --check` | No |
| Figures | `python thesis_figures/make_figures.py` | No |
| layers ArcGIS | `python thesis_figures/build_arcgis_layers.py` | No |

## 4. Short workflow without Earth Engine

To reproduce chapter results v3 figures and layers for ArcGIS Pro only (Step 38 onward) request the following files from the researcher and place them at the indicated paths, without calling Google Earth Engine:

| File | Use |
|---|---|
| `Final_Products/Safaga_Urban_2003_Final.tif`, `_2014_Final.tif`, `_2025_Observed.tif` | frozen maps (primary input, georeferencing reference) |
| `Drivers/drv2003_slope.tif`, `drv2003_dist_coast.tif`, `drv2003_dist_port.tif` | static drivers and terrain mask |
| `Model/Safaga_Constraints_Planned_2035.tif` | Planned growth constraints |
| `local/restricted_area.json` | Special-use area mask (internal, excluded) |
| `2003/Safaga_feat2003.tif`, `2014/Safaga_feat2014.tif`, `2025/Safaga_feat2025.tif` | Predictor stacks (water rules and map backgrounds) |
| `Final_Products/Safaga_Urban_2025_Predicted.tif`, `Safaga_Urban_2035_Predicted.tif`, `_Compact.tif`, `_Planned.tif`, and `Model/Safaga_Growth_2003_2014.tif`, `Safaga_Growth_2014_2025.tif`, `Safaga_Predicted_2025_PRFonly.tif` | for verification `--check` only (compare rerun with original outputs) |

while `Model/grid_config.json` and threshold tables (`Tables/04_seed_thresholds.csv` and `19_seed_thresholds_2014.csv` and `29c_seed_thresholds_2025.csv`) are included in the repository. then:

<div dir="ltr">

```bash
python scripts/38_terrain_rule_revision.py --check
python thesis_figures/make_figures.py
python thesis_figures/build_arcgis_layers.py
```

</div>

## 5. Verifying reproducibility

1. **Final map checksums:** Compare the checksum SHA-256 for each file in `Final_Products/` against `Final_Products/checksums.csv`.
2. **Modeling workflow:** reruns `38_terrain_rule_revision.py --check` Steps 24–35 with an empty mask and compares results to frozen outputs (growth in both periods, both predictions for 2025, and scenarios for 2035 all three), all results should be `PASS (0 px differ)`, then applies the terrain rule.
3. **Numerical results:** Compare calculated results with `Revision_TerrainRule/38_terrain_rule_summary.csv` and `38_terrain_rule_numbers.json`.
4. **Figures:** reruns `make_figures.py` Chapter figure generation v3 at identical dimensions, testing confirmed pixel-for-pixel agreement.

## 6. Approximate runtime

- Steps running in Earth Engine: minutes per step, depending on server load.
- Step 38 with `--check`: Two runs (first with an empty mask, then with the rule), each trains two random forest models (700 trees) including cross-validation and permutation importance, and 132 simulations for both CA calibration grids, followed by prediction and scenario simulations. Runtime depends on CPU core count because training uses all available cores.

## 7. Versions recorded in Git

Each accepted step was committed to the project's local Git repository with its date. Preregistered rules were also committed before execution (including the prediction freeze for 2025 and validation rules). This repository is a clean copy prepared for publication, excluding earlier version history and large datasets.

## 8. Running in Google Colab

1. Upload the project folder to Google Drive, and open `Safaga_Chapter5_Colab.ipynb` in Colab.
2. In the first cell, edit the project path on Drive and the project ID for Earth Engine, then run cells in order.
3. **Part A:** Steps 01–31 (Reclassification), then compare maps against checksums `Final_Products/checksums.csv` (PASS or DIFF for each map).
4. **Part B:** Steps 32–36 then `38 --check`.
5. **Part C:** Steps 63a, 63, 64, 65 and 66, then the results table and figures, and a compressed output archive.
6. The local file `local/restricted_area.json` is required as for local execution.

</div>
