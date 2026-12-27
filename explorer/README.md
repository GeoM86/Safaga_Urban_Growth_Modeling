# Safaga urban growth atlas

[Open the live atlas](https://geom86.github.io/Safaga_Urban_Growth_Modeling/) or download [the standalone HTML file](../docs/explorer.html) and open it locally. The viewer needs no server, network requests, account or access token. Links to GitHub require an internet connection.

## A two-minute comparison

1. Leave the left map at **2025** and choose **2045 · BAU** on the right. Select **City** to zoom. Both maps move together.
2. Choose **2045 · BAU** on the left and **2045 · Planned** on the right. The net difference in total area is zero. The spatial pattern changes because planned growth excludes three constraint zones.
3. Compare the wadi counts for 2035–2045. Business as usual places 2,436 new cells in the screening zone. Planned growth places none there by construction. This comparison cannot establish flood safety.
4. Select a different calibration period to compare permutation importance. Download the scenario table to inspect all six results.

## Recalculate the published indicators

From the repository root, run the following with Python 3.9 or later. It uses only the standard library.

```bash
python explorer/check.py
```

The check reads the Step 38 civilian cell counts, Step 63 model JSON files and the final scenario CSVs. It computes the area from each cell count, reconstructs FoM from the confusion counts and checks the atlas values. It does not retrain classifiers, reconstruct raster geometry or test the model on new observations.

## Build the standalone page

The checked-in viewer already contains the map display data. Rebuilding from the original GIS products requires the Step 66 presentation folder available from the researcher, along with NumPy, rasterio and Pillow. The full analytical workflow has [separate requirements](../docs/07_reproduce.md).

```bash
python explorer/build.py "/path/to/ArcGIS_Pro_Chapter5"
python explorer/check.py
```

The builder checks dimensions, CRS, affine transform, mapped and projected cell counts and continuity of each 2035 allocation into 2045. It uses only the civilian display layers and a shaded backdrop derived from the 2025 true-color composite. No internal mask or raw GeoTIFF is included in the page. The map coordinates refer to cell centers in WGS 84 / UTM zone 36N.

The published site serves a copy of `docs/explorer.html` as `index.html` on the `gh-pages` branch. Rebuild and check the page before updating that copy.

## Interpretation

- Teal represents the mapped civilian footprint for the selected historical year or the 2025 baseline for projections. Yellow and coral show additions in successive decades.
- Each future decade adds 6,480 cells under gross demand. Net demand is an alternative assumption shown as totals only. The map does not display a net-demand simulation.
- Wadi, slope and coastal counts can overlap. Infill and patch statistics refer to the selected decade.
- The 2025 comparison informed the choice of M2. See [model selection and limitations](../docs/08_limitations.md) before interpreting the reported performance.
