<div dir="ltr">

# Cartographic layers for ArcGIS Pro (after the terrain rule)

These layers contain the data used for chapter maps (Figures 4 and 6 and 8 and 9 and 11) in version v3, ready to open directly in ArcGIS Pro for final cartography.

## General specifications

- Coordinate system: WGS 1984 / UTM Zone 36N (EPSG:32636), same as the project coordinate system.
- Grid: same project reference grid (cells 30 m, 258 columns × 628 rows), ensuring cell-by-cell alignment with frozen maps.
- Format: GeoTIFF single-band 8-bit, embedded colors match chapter figures, so colors appear on import.
- Value 255 means NoData, cells outside all classes are transparent over the background.
- Each layer includes a file `.tif.vat.dbf`, containing the attribute table (Value and Count and Class) with English class names matching figure legends.
- The special-use area never appears in output layers, all built-up classes are " civilian " only, as in the chapter figures.

## Files

| File | Figure | Values and colors |
|---|---|---|
| `Fig04_Urban_2003.tif` and `Fig04_Urban_2014.tif` and `Fig04_Urban_2025.tif` | 4 | 1 = civilian built-up land (blue #2a78d6) |
| `Fig04_TerrainMask.shp` (+ .shx .dbf .prj .cpg) | 4 | Terrain mask polygons: `part` = massif (Mountain massifs 26.76 km²) or hills (Hills 4.03 km²), dashed outlines without fill |
| `Fig06_Growth_2003_2014.tif` | 6 (A) | 1 = built-up 2003 (light blue #86b6ef), 2 = growth 2003–2014 (orange #eb6834) |
| `Fig06_Growth_2014_2025.tif` | 6 (B) | 1 = built-up 2014, 2 = Observed growth 2014–2025 (same colors) |
| `Fig08a_GrowthProbability_2003_2014.tif` | 8 (A) | Growth probability from 0 to 1 (Float32, and NoData = -9999) for manual classification |
| `Fig08a_GrowthProbability_classes.tif` | 8 (A) | same probability grouped into 5 classes as in the figure: 1 = 0–0.2 … 5 = 0.8–1.0 (from #cde2fb to #0d366b) |
| `Fig08a_Urban_2003.tif` | 8 (A) | 1 = built-up 2003 (amber #eda100) over the probability layer |
| `Fig08b_Predicted_2025.tif` | 8 (B) | 1 = built-up 2014 (light blue), 2 = predicted growth 2014–2025 (orange) |
| `Fig09_Validation_2025.tif` | 9 | 1 = built-up 2014 (grey #c9c8c3), 2 = hits (blue #2a78d6), 3 = misses (orange #eb6834), 4 = false alarms (green #1baf7a) |
| `Fig11_Scenario2035_BAU.tif` and `_Compact.tif` and `_Planned.tif` | 11 | 1 = built-up 2025 (light blue), 2 = new built-up land 2025–2035 (orange) |
| `Fig11_Constraints.tif` | 11 | 1 = Wadi and flood corridors, 2 = coastal setback 200 m, 3 = both (all colored #afe3d0) |
| `Background_2025_TrueColour.tif` | Background for all maps | composite 2025 true color (SR_B3, SR_B2, SR_B1) with stretch 2–98%, and 0 = NoData |

## Cell count by class (for comparison against the chapter)

| Layer | Count | Area |
|---|---|---|
| civilian built-up land 2003 / 2014 / 2025 | 11,350 / 12,887 / 16,639 | 10.22 / 11.60 / 14.98 km² |
| growth 2003–2014 / 2014–2025 | 5,265 / 7,128 | 4.74 / 6.42 km² |
| predicted growth 2014–2025 | 5,265 | — |
| Hits / Misses / false alarms | 2,255 / 4,873 / 2,966 | table 20 |
| new built-up land 2025–2035 (each scenario) | 6,480 | 5.83 km² |

Area = cell count × 0.0009 km².

## Workflow in ArcGIS Pro

1. Open the project or a new map, set the map coordinate system to WGS 1984 UTM Zone 36N.
2. from Add Data Add `Background_2025_TrueColour.tif` First, place the figure layer above it.
3. Colors load automatically from the color table (Colormap). To display class names in the legend (Legend): from Symbology choose Unique Values field `Class`, colors and names become editable.
4. To match the chapter figures:
   - Background: Transparency approximately 45%.
   - probability and constraint layers: Transparency approximately 15%.
   - built-up and growth layers: fully opaque.
5. Terrain mask (Figure 4): Add `Fig04_TerrainMask.shp`, set fill to No Color dark grey dashed outline of width 0.6 approximately.
6. For Figure 9 (B) city detail: use the same layer in a Map Frame second frame extending approximately from 588.0 to 595.3 km east, and from 2956.0 to 2962.4 km north.

## Notes

- Original analytical layers (encoding 0 and 1 across the entire study area) located in the parent folder `Revision_TerrainRule`. These layers serve only for display and cartography.
- Frozen maps remain unchanged, Display layers exclude built-up cells inside the terrain mask as in the chapter.
- The terrain rule leaves the constraint layer unchanged, because it derives from slope, coastline and data from MERIT Hydro only.

</div>
