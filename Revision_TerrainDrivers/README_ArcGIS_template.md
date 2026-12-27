# Chapter 5 figure production guide for ArcGIS Pro

**Coordinate system for all layers:** WGS 1984 UTM Zone 36N (EPSG:32636). cell 30 m, All layers share the same reference grid (258 columns × 628 rows).

**Special raster values:**
- 255 = outside the study area in categorical layers (NoData).
- −9999 = NoData for numerical layers.

**Colors:** Categorical layers include a file .clr with the same basename. ArcGIS Pro automatically read as Colormap. if unavailable, select Symbology, then Unique Values, apply the colors listed below.

**special-use area:** excluded from all built-up and growth layers, do not display it on any map.

**Two map extents (in meters):**
- **full study area:** from 587,565 to 595,305 east, and from 2,950,995 to 2,969,835 north.
- **City detail:** from 588,000 to 595,300 east, and from 2,956,000 to 2,962,400 north. This extent is also available as a ready-made feature in 00_Vectors/City_zone_frame.shp.

**Layers common to most maps:**
- **Background:** 00_Background/TrueColor_YYYY_RGB.tif. set transparency to approximately 45%.
- **City frame:** 00_Vectors/City_zone_frame.shp, thin black line on full study area panels.
- **Zone boundaries:** 00_Vectors/Zone_limits.shp, at 2,956 and 2,962 km north. optional.

**Municipal boundary (Decision 25-11): omit from result maps.** It crosses only the northern edge of the study area, and derives from Figure (2-2) at approximately ±150 m. File 00_Vectors/Cordon_boundary_from_Fig2-2.shp provided for reference only, or for a general location map showing the entire boundary.

---

## Figures to produce

| Chapter figure | Layers | Colors | Layout (Layout) |
|---|---|---|---|
| (5-3) Built-up footprint 2003 and 2014 and 2025 | Fig_5-3_Urban_maps/Urban_YYYY_civilian.tif | 1 = built-up #86b6ef | 3 side-by-side maps, use the corresponding year as background |
| (5-4) growth 2003–2014 and 2014–2025 | Fig_5-4_Growth_maps/Growth_*.tif | 1 = Initial built-up land #c9c9c9, and 2 = growth #eb6834 | two maps |
| (5-5) Terrain and geology | Fig_5-5_Terrain_geology/: elevation, and TPI, distance to wadis, and Geology_groups, and Wadi_flood_zone_MERIT | elevation: Elevation ramp with contours every 50 m (tool Contour). TPI: from −15 (blue) to +15 (red). Distance to wadis: from 0 to 600 m, show the corridor in blue #1f78b4. geology: G1 #fff2ae, and G2 #e0c27a, and G3 #c9b400, and G4 #0b7783, and 5 = outside the figure (2-2) #c8c8c8 | 4 full study area panels, **without** zoom, to keep mountains visible |
| (5-7) Growth probability and prediction for 2025 | Fig_5-7_Probability_prediction/: Growth_probability_2014_state.tif and Predicted_2025.tif | probability: viridis from 0 to 1. Prediction: 1 = built-up 2014 #86b6ef, and 2 = predicted growth #eb6834 | (A) Probability across the full study area, and (B) Prediction across the full study area, and (C) City prediction detail |
| (5-8) Validating the prediction for 2025 | Fig_5-8_Validation_2025/Validation_classes_2025.tif, and West_junction_area.shp | 1 = built-up 2014 #c9c9c9, and 2 = hits #2a9d4b (2,301), and 3 = misses #d7301f (4,827), and 4 = false alarms #f2b134 (2,943). Junction area: dashed black outline | (A) full study area, and (B) city detail |
| (5-10) Scenarios 2035 | Fig_5-10_5-11_Scenarios/Scenario_{BAU,Compact,Planned}_2035.tif, and Constraint_zone_wadi_plus_200m_setback.tif | 1 = built-up 2025 #86b6ef, and 2 = growth 2025–2035 #eb6834. Constraints #afe3d0 with transparency 15% | top row with 3 full study area maps, bottom row with 3 city detail maps |
| (5-11) Scenarios 2035 and 2045 | Scenario_*_2045.tif | Same colors as (5-10), plus 3 = growth 2035–2045 #8b1a1a | Same layout as (5-10) |

**Scenario codes:**
- BAU = business as usual.
- Compact = Compact growth.
- Planned = Planned growth.

**Required map elements:** North arrow, scale bar (0–2 km), coordinates UTM in kilometers on the frame, legend. On full study area panels, outline the city frame in thin black.

**Titles and sources:** use the text below each figure in Word. place the source above the title, Figure inline.

---

## Non-map figures (do not require ArcGIS)

These figures are complete PNG in Figures_as_in_chapter, data available in Charts_data to redraw them in Excel:
- (5-1) workflow diagram.
- (5-6) Driver importance: Fig_5-6_driver_importance.csv.
- (5-9) Model performance: Fig_5-9_model_performance.csv.
- (5-12) Area trends: Fig_5-12_civilian_area_2003_2045.csv. This file contains gross and net demand.

Figure (5-2) (composites) unchanged from the original chapter. to reproduce it in ArcGIS, use backgrounds from 00_Background.

## Replacing figures in Word

A matching numbered image exists for each chapter figure in Figures_as_in_chapter. Recreate the map with the same layout, export at PNG at resolution 300 dpi width approximately 16 cm. then in Word: right-click the image, followed by Change Picture, followed by From a File. This preserves formatting, title and source.

**generated from:** scripts/66_arcgis_package.py (adopted model M2).
