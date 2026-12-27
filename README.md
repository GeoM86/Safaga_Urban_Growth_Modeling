# Spatial Modeling and Future Vision of Urban Growth in Safaga City, Red Sea, Egypt (2003–2045)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GeoM86/Safaga_Urban_Growth_Modeling/blob/main/Safaga_Chapter5_Colab.ipynb)

**Researcher** — Mohamed Abdelraheem, Department of Geography and Geographic Information Systems, Faculty of Arts, Qena University

This repository accompanies a master's thesis. It contains the scripts, methods, output tables and instructions needed to reproduce the chapter on spatial modeling of urban growth.

## Overview

The study maps built-up and non-built-up land in Safaga at 30 m resolution for 2003, 2014 and 2025. It examines where the city grew and which factors influenced growth, then combines random forests and cellular automata (RF–CA) to simulate future development.

1. **Data preparation.** Seasonal median composites for June–October use Landsat 5 TM, 8 OLI and 9 OLI-2 imagery in Google Earth Engine. All layers share a 30 m reference grid aligned with the native Landsat grid (EPSG:32636).
2. **Built-up mapping.** The random forest classifier uses eleven predictors and training samples derived from GHSL seeds and blind visual review. Five-fold spatial cross-validation uses 1 km² blocks. The map for each year is then frozen.
3. **Urban change.** Documented rules address urban persistence, desert roads, the civilian study area and terrain. The analysis quantifies growth, growth rates and drivers.
4. **RF–CA validation.** Calibration used only 2003–2014. The 2025 prediction was frozen before any imagery from that year was requested, then evaluated against the independently observed 2025 map.
5. **Projections.** After recalibration on 2014–2025, simulations project growth to 2035 and then from 2035 to 2045 under three scenarios — business as usual, compact growth and planned growth.
6. **Physical drivers (November 2026 update).** Additional predictors include SRTM elevation, topographic position index (TPI), distance to drainage corridors derived from MERIT Hydro and four lithological groups digitized from the Chapter 2 map. M2 achieved the highest 2025 validation figure of merit (FoM) and was selected. The workflow now runs in **Google Colab** via `Safaga_Chapter5_Colab.ipynb`.

![Modeling workflow](docs/figures/Fig01_workflow.png)

### Selected figures

| Elevation, contours, TPI, distance to wadis and rock groups | 2025 validation showing hits, misses and false alarms |
|---|---|
| ![Physical drivers](docs/figures/ch5/Fig_5-04_terrain_geology_drivers.png) | ![2025 validation](docs/figures/ch5/Fig_5-07_validation_2025.png) |

![Scenarios for 2035 and 2045](docs/figures/ch5/Fig_5-09_scenarios_2035_2045.png)

![Civilian built-up area, 2003–2045](docs/figures/ch5/Fig_5-10_civilian_area_2003_2045.png)

## Methodological principles

- Every layer uses the same `crs`, `crsTransform` and dimensions. Automated checks follow every export.
- To prevent leakage, the model predicting 2025 was trained and calibrated without the observed 2025 map. Drivers reflect conditions at the start of each period.
- Decision rules and thresholds were recorded before their respective tests and applied as specified. The terrain rule in Step 38 was introduced after validation. See the disclosures below for subsequent model selection.
- Frozen maps remain unchanged. Documented analytical rules handle known errors.
- Numbered scripts, a fixed random seed (42), SHA-256 checksums and overwrite protection support reproducibility.

## Repository contents

```text
Safaga_Urban_Growth_Modeling/
├── README.md                     This overview
├── docs/                         Detailed documentation
├── Safaga_Chapter5_Colab.ipynb   Colab workflow and checksum verification
├── scripts/                      Steps 01–66, including ArcGIS Pro arcpy scripts 41–44
├── thesis_figures/               Figures 3–12, ArcGIS Pro layers and Figure 1 update
├── Tables/                       Stepwise CSV results and Final_Summary.xlsx
├── AOI/                          Study boundary in Shapefile and GeoPackage formats
├── Model/grid_config.json        Reference grid definition
├── 2003/ 2014/ 2025/labelling/   Researcher's blind-review labels and protocol
├── Final_Products/checksums.csv  SHA-256 checksums for final maps
├── Revision_TerrainRule/         Step 38 results and ArcGIS layer guide
├── Revision_TerrainDrivers/      Steps 63a–66, preregistration, results, correlations and geology transfer
├── 2035/ 2045/                   M2 scenario results, net-demand sensitivity and 2045 preregistration
├── Revision_RingRoad/ Revision_DesertRoads/ Revision_Cleanup/   Output revisions 39–51
├── Revision_Reclassification/    Future reclassification protocol and training points (52–54)
├── docs/figures/ch5/             Chapter 5 figures with final numbering
├── environment.yml, requirements.txt   Environment and dependencies
├── CITATION.cff                  Citation metadata
└── requirements_used.txt         Full inventory of packages used
```

Large files such as satellite composites, maps, driver layers and model rasters are excluded. Regenerate them with the scripts or request them from the researcher. See [data sources](docs/01_data.md).

## Workflow and scripts

| Stage | Steps |
|---|---|
| Reference grid and 2003 map | `01`–`16` Grid, Landsat 5 inventory, composite, GHSL seeds, sampling, spatial validation, experiments, blind review, balancing and map freeze |
| 2014 map | `17`–`23` Inventory, composite, seeds, samples, review sheet, model and freeze |
| 2003–2014 calibration | `24` Roads and growth, `25` drivers, `26` RF growth probability, `27` CA calibration, `27b` regional demand test |
| 2025 prediction | `28` Frozen before retrieving any 2025 imagery |
| 2025 map | `29a`–`29e`, then `30` modeling and `31` freeze |
| Validation | `32` Preregistered rules |
| 2035 projections | `33` Recalibration, `34` business as usual, `35` compact and planned growth |
| Finalization | `36` Final products and summary table, `37` intra-observer agreement |
| Revision | `38` Terrain rule and rerun of Steps 24–35 |
| Output revisions | `39`–`40b` Ring road and desert road rules excluded from reported estimates, `41`–`44` ArcGIS Pro display layer cleanup (arcpy), `45`–`51` final figures |
| Future reclassification | `52`–`54` Inventory, true-color composites and training points |
| 2045 | `55`–`62` Initial 2045 projection and figures using Step 38 results |
| Physical drivers (adopted version) | `63a` Geology transfer, `63` M0–M2 validation and 2035/2045 projections, `64` figures, `65` net-demand sensitivity, `66` ArcGIS Pro package |
| Figures | `thesis_figures/` |

See the [step-by-step guide](docs/03_steps.md).

## Key results for M2 with terrain and geology

| Metric | Value |
|---|---|
| Spatial validation F1 for built-up land in 2003 / 2014 / 2025 | 0.771 / 0.776 / 0.783 |
| Civilian built-up area in 2003 / 2014 / 2025 | 10.22 / 11.60 / 14.98 km² |
| Growth in 2003–2014 / 2014–2025 | 4.74 / 6.42 km² (5,265 / 7,128 cells) |
| Growth probability AUC in 2003–2014 / 2014–2025 | 0.833 ± 0.018 / 0.873 ± 0.017 |
| Calibration FoM for 2003–2014 (7 × 7 neighborhood) | 0.286 |
| **Independent 2025 validation FoM** | **0.229** (five-driver M0 0.223, probability alone 0.200, excluding the western junction 0.259) |
| Quantity / allocation disagreement | 2.01% / 6.26% |
| Projected civilian built-up area in 2035 / 2045 under gross demand | 20.81 / 26.64 km² |
| Net-demand sensitivity in 2035 / 2045 | 18.04 / 21.11 km² |
| Share of 2025 civilian built-up area on coastal and wadi deposits | 91.8% (deposits cover 60.3% of the study area) |

[Key results](docs/06_results.md) compares M0, M1 and M2 and reports estimates before the terrain rule.

> Tables for Steps 24–36 in `Tables/` retain the original results. Step 38 in `Revision_TerrainRule/` provides the terrain-adjusted values. See the [table guide](docs/09_tables.md).

## Quick start

**Google Colab.** Click **Open in Colab** above or open `Safaga_Chapter5_Colab.ipynb` in Colab. Run the cells in order. The notebook mounts Google Drive, copies the project into a working folder and updates the scripts from GitHub. For private access, store a GitHub token in Colab Secrets as `GITHUB_TOKEN`. The notebook connects to Earth Engine, repeats classification (01–31), verifies checksums, runs the model (32–38) and processes physical drivers and figures (63a–66).

**Local environment**

```bash
conda env create -f environment.yml
conda activate safaga
earthengine authenticate            # Once for steps that use Google Earth Engine
python scripts/01_setup_grid.py     # Then run the remaining scripts in order
python scripts/38_terrain_rule_revision.py --check
python thesis_figures/make_figures.py
```

Run each script from the repository root. Scripts stop before replacing a different existing output unless you supply `--overwrite`. Exceptions include Step 36 and the `--score` option in Step 37. See the [reproduction guide](docs/07_reproduce.md).

> Step 16 onward requires `local/restricted_area.json`, an internal special-use area mask available from the researcher. It is excluded from the repository. See [reproduction requirements](docs/07_reproduce.md).

## Documentation

| File | Contents |
|---|---|
| [docs/01_data.md](docs/01_data.md) | Data sources, reference grid and included or excluded files |
| [docs/02_environment.md](docs/02_environment.md) | Environment, library versions and roles |
| [docs/03_steps.md](docs/03_steps.md) | Objectives, inputs, processing, outputs and results of Steps 01–66 |
| [docs/04_methods.md](docs/04_methods.md) | Methods, equations and thresholds |
| [docs/05_decisions.md](docs/05_decisions.md) | Preregistered decision rules and decision log |
| [docs/06_results.md](docs/06_results.md) | Main results |
| [docs/07_reproduce.md](docs/07_reproduce.md) | Reproducing the analysis |
| [docs/08_limitations.md](docs/08_limitations.md) | Limitations and uncertainty |
| [docs/09_tables.md](docs/09_tables.md) | Table inventory |
| [docs/10_figures.md](docs/10_figures.md) | Figure scripts and ArcGIS Pro layers |
| [docs/11_references.md](docs/11_references.md) | Key methodological references |

## Disclosures

- An AI coding assistant helped write scripts and provided an initial visual reading of blind-review sheets. The researcher supervised and reviewed this work and made all methodological decisions.
- The terrain rule (Step 38) was introduced after the 2025 prediction was validated. Validation FoM rose from 0.217 to 0.223.
- The physical-driver selection rule (Step 63) was also defined after validation. It selects the candidate with the highest 2025 FoM if it exceeds M0. This rule and the net-demand sensitivity test (Amendment B) are disclosed in `Revision_TerrainDrivers/preregistration_terrain_drivers.md`.

## Citation and licensing

GitHub's **Cite this repository** option uses [`CITATION.cff`](CITATION.cff). The researcher reserves all rights until the thesis defense. Suggested licenses for a public release are MIT for code and CC BY 4.0 for documentation and tables.

## Before public release

The repository was prepared as a private research archive. The special-use mask coordinates were moved into `local/restricted_area.json`, which is excluded by `.gitignore` and read by `scripts/local_config.py`. The mask is neither displayed nor exported as a layer. The repository was created from a clean copy to keep those coordinates out of Git history.

Before publication, review the researcher's Google Earth Engine project identifier in the scripts and choose licenses for the code, documentation and tables. The project identifier is specific to the researcher but is not a secret.
