<div dir="ltr">

# Data sources

## 1. Study area and reference grid

- **Study area:** Safaga and its hinterland on the Red Sea coast, from `AOI/Safaga_AOI.shp` in EPSG:32636, and its dissolved counterpart `AOI/Safaga_AOI_dissolved_32636.gpkg` (Step 01).
- **Reference grid (Master Grid):** defined in `Model/grid_config.json`:
  - coordinate system WGS 1984 / UTM Zone 36N (EPSG:32636).
  - 30 m cells, 258 columns × 628 rows, with the northwest corner at (587565, 2969835).
  - Cell edges are offset by 15 m from multiples of 30 m, aligning the grid with native Landsat Collection 2 products, so the original pixel values are read without resampling.
  - Each layer is exported with explicit `crs` and `crsTransform` and dimensions. Automated checks then verify (the coordinate system, cell size, dimensions, origin, and values of NoData outside the study area).
- **Analysis zones:** by cell-center northing: South (below 2,956 km), City (2,956–2,962 km), and North–resorts (2,962 km or more).

## 2. Data sources

| Source | Identifier in Google Earth Engine | Period | Use |
|---|---|---|---|
| Landsat 5 TM (C2 L2, Tier 1) | `LANDSAT/LT05/C02/T1_L2` | 23 June – 13 October 2003 (search window spans the full year) | composite 2003 and built-up map |
| Landsat 8 OLI (C2 L2, Tier 1) | `LANDSAT/LC08/C02/T1_L2` | 5 June – 27 October 2014 (search window 1 June – 31 October) | 2014 composite and built-up map |
| Landsat 8 OLI + Landsat 9 OLI-2 | `LANDSAT/LC08/C02/T1_L2` + `LANDSAT/LC09/C02/T1_L2` | 3 June – 25 October 2025 (search window 1 June – 31 October) | composite 2025 and observed map |
| SRTM (1 arc-seconds, version 3) | `USGS/SRTMGL1_003` | February 2000 | slope (classification predictor, growth driver, terrain rule, and constraint for) and elevation (for sensitivity testing and the water mask) |
| GHS-BUILT-S R2023A | `JRC/GHSL/P2023A/GHS_BUILT_S` | epochs 2000/2005 and 2010/2015 and 2015/2020 | candidate seeds for built-up training samples only |
| MERIT Hydro v1.0.1 | `MERIT/Hydro/v1_0_1` | — | indicative wadi and flood corridors for planned growth |
| Researcher's field knowledge | — | — | interpretation key, blind-review labels, port location, special-use area, and northwestern hills |

Notes:

- The study area lies in the overlap between rows 041 and 042 on path 174 (WRS-2). Scenes from the same date form one mosaic (one observation per acquisition date), no scene is discarded.
- The two epochs excluded from GHSL for the years 2025 and 2030 represent temporal extrapolations rather than observations.
- Drivers exclude maps from OpenStreetMap and any data later than the start of each period.

### Sources added in November 2026 (Physical drivers)

- **SRTM** at one arc-second resolution: elevation, topographic position (TPI using a window of 330 m), and contours every 50 m for display.
- **MERIT Hydro** (version 1.0.1): Wadi and flood corridors (contributing area ≥ 1 km² or HAND ≤ 5 m), used to calculate distance to wadis.
- **Lithological map:** Figure (2-2) from Chapter 2 (`Revision_TerrainDrivers/source/Fig_2-2_rock_units.png`), transferred to the reference grid in Step 63a, and aggregated into four groups.

## 3. Included files

| Folder / File | Contents |
|---|---|
| `scripts/` | All scripts for Steps 01–38 as used |
| `Tables/` | Stepwise results tables (105 files CSV) and `Final_Summary.xlsx` |
| `AOI/` | Study area boundary |
| `Model/grid_config.json` | Reference grid specification |
| `2003/labelling/`, `2014/labelling/`, `2025/labelling/` | Researcher's blind visual review labels, key files, and the labeling protocol for 2003 |
| `2003/methodology_notes_2003.md` | Model decision history for 2003 |
| `Final_Products/checksums.csv` | checksums SHA-256 for the final maps |
| `Revision_TerrainRule/` | Summary and numerical results of Step 38, and layer guide for ArcGIS Pro |
| `thesis_figures/` | Chapter figure scripts and layers for ArcGIS Pro |

## 4. Excluded files

The following files are large or reproducible, and remain with the researcher:

| Folder | Contents | How to obtain them |
|---|---|---|
| `2003/`, `2014/`, `2025/` | composites (`Safaga_feat<year>.tif`), built-up maps, sample layers, candidates, review sheets (PDF), and previews | Steps 03–31 (require Google Earth Engine) |
| `Drivers/` | Drivers and road layers | Steps 24 and 25 and 28 and 32 and 34 |
| `Model/*.tif` | Growth layers, zones, probabilities, simulations, and constraints | Steps 24–35 |
| `2035/`, `Final_Products/*.tif` | maps 2035 and final products | Steps 34–36 |
| `Revision_TerrainRule/*.tif`, `ArcGIS_Layers/` | Terrain rule and cartographic layers | Step 38 and `thesis_figures/build_arcgis_layers.py` |
| `Thesis/` | Thesis files | — |

Blind-review labels are researcher inputs that cannot be regenerated automatically, so the repository includes them.

## 5. Map encoding

- Built-up maps: `0` = non-built-up, `1` = built-up, `255` = NoData outside the study area.
- Probability and driver maps: `float32`, and `-9999` = NoData.
- Area = cell count × 900 m ² (planar in EPSG:32636, consistent with ArcGIS Pro), Geodesic area is also computed in Google Earth Engine for comparison.

</div>
