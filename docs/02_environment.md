<div dir="ltr">

# Environment and libraries

## 1. Computing environments

The analysis uses two complementary environments:

1. **Google Earth Engine** (Python interface): Landsat imagery retrieval, cloud masking, median compositing, spectral index calculation, random forest classification of built-up land (`ee.Classifier.smileRandomForest`) spatial validation, and export to the reference grid using `ee.data.computePixels`.
2. **Local Python** (Anaconda distribution, version 3.14): automated layer checks, growth detection, driver calculation, growth probability modeling (scikit-learn), cellular automata modeling (NumPy / SciPy), and preliminary tables and figures.

Final cartographic production uses **ArcGIS Pro** with layers produced by Step 36 and Step 38 (see [Figures and layers for ArcGIS Pro](10_figures.md)).

## 2. Libraries and their roles

| Library | Version used | Role in the project | Steps importing it directly |
|---|---|---|---|
| Python | 3.14 | Runtime | All steps |
| earthengine-api (`ee`) | 1.7.48 | Connection to Google Earth Engine: imagery, composites, classification, and export | 01–09, 11–20, 22, 23, 25, 28, 29a–29d, 30, 34, 35 |
| NumPy | 2.4.6 | Array operations, and cellular automata simulation | Most steps |
| SciPy | 1.18.0 | Morphological operations (road and terrain rules), Euclidean distances, candidates, and connected-component labeling | 04, 05, 08, 10, 12, 20, 24, 25, 27, 28, 34, 35, 38 |
| scikit-learn | 1.9.x (Results reproduced with version 1.9.1) | Growth probability model (`RandomForestClassifier`), spatial fold assignment (`StratifiedGroupKFold`), accuracy metrics, and permutation importance | 05, 26, 28, 33, 34, 38 |
| rasterio | 1.5.2 | Reading and writing rasters on the reference grid, and verifying them automatically | Most steps |
| geopandas | 1.2.0 | Reading study boundaries and sample layers (GeoPackage) | Most steps 01–35 |
| shapely | 2.2.0 | Polygon geometry operations | Most steps 01–30 |
| pyproj | 3.8.0 | Coordinate conversion between UTM and the projection Mollweide used by layer GHSL, and ellipsoidal area calculation | 01, 04, 07, 19 |
| pyogrio | 0.13.0 | Vector layer input/output engine (GeoPackage and Shapefile) for geopandas | via geopandas |
| pandas | from the Anaconda distribution | tables, and writing `Final_Summary.xlsx` | 06, 09, 11–15, 20–22, 29e, 30, 36, 37 |
| openpyxl | from the Anaconda distribution | File writer for Excel | 36 |
| matplotlib | 3.11.0 | Previews, blind-review sheets (PDF), and chapter maps | Most steps and `thesis_figures` |
| tifffile | from the Anaconda distribution | Reading and writing GeoTIFF when unavailable rasterio, and layers for ArcGIS Pro | 38, `thesis_figures` |
| Pillow | from the Anaconda distribution | Image processing for Figure 1 | `thesis_figures` |
| Playwright + Chromium | 1.56 | Arabic charts (SVG) in the font DejaVu Sans from right to left | `thesis_figures` |
| Git | — | Version control and dated records of preregistered rules | All steps |
| ArcGIS Pro | — | Final map production | after Steps 36 and 38 |

Many steps reuse earlier functions by loading them with `importlib` (For example, Step 20 functions from Step 05 for fold assignment, and Step 32 the road rule from Step 24), so they also require the earlier dependencies, Install all libraries together from `environment.yml`.

The complete list of installed packages (output of `pip freeze` for environment Anaconda) is stored in `requirements_used.txt`, while `environment.yml` and `requirements.txt` list only required project packages.

## 3. Environment setup

### using conda (recommended)

<div dir="ltr">

```bash
conda env create -f environment.yml
conda activate safaga
```

</div>

### using pip

<div dir="ltr">

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

</div>

### Google Earth Engine

1. A registered account on Google Earth Engine and a project on Google Cloud with this service enabled Earth Engine API.
2. One-time authentication: `earthengine authenticate`.
3. Project identifier variable `EE_PROJECT` (in scripts 01–16, other scripts import it from these files), Replace it with your project ID when using another account.

### Arabic charts (optional)

<div dir="ltr">

```bash
pip install playwright
python -m playwright install chromium
```

</div>

## 4. Reproducibility notes

- Random seed 42 fixed for all random operations (sample selection, fold assignment, random forest training, and spatial thinning).
- The analysis and modeling workflow was rerun (Steps 24–35) in an independent environment (Linux, and NumPy 2.5.3, and SciPy 1.18.1, and scikit-learn 1.9.1) and reproduced the original maps cell for cell. The option `--check` in Step 38 performs this check automatically.
- Substantially different versions of scikit-learn may produce different trees, so use the versions listed above.
- The interpreter path for Python in the script instructions (`C:/Users/DELL/anaconda3/python.exe`) refers to the researcher's machine, you can simply use `python` from the active environment.

## 5. Update: Google Colab and ArcGIS Pro (November 2026)

- **Google Colab** is now the standard runtime: The notebook `Safaga_Chapter5_Colab.ipynb` installs missing libraries, mounts Google Drive, authenticates with Earth Engine using the researcher's project ID, and runs the scripts unchanged. The workflow was also rerun on Linux with newer versions and reproduced the maps cell for cell.
- **ArcGIS Pro (Python bundled, `arcpy`):** scripts 41–44 run from the console in Python in ArcGIS Pro or with the command `"C:/Program Files/ArcGIS/Pro/bin/Python/Scripts/propy.bat" scripts/41_arcgis_pro_cleanup.py`, and use `arcpy` (reading, writing and adding layers to the map) with NumPy and SciPy (`label`, `binary_opening`, `distance_transform_edt`, `uniform_filter`) to clean built-up display layers. The path `ROOT` at the top of each script refers to the researcher's computer and must be adjusted.
- **New data sources:** SRTM at one arc-second resolution, and MERIT Hydro (version 1.0.1), and the Chapter 2 lithological map.

</div>
