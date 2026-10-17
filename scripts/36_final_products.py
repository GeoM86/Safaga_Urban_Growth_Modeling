"""
Step 36 - Final products for ArcGIS Pro and the summary workbook (closing the technical phase).

Safaga Urban Growth Modeling (MSc thesis).

  1. Every final map and growth-probability map is checked against the master grid (CRS EPSG:32636, 30 m, size,
     origin, NoData exactly outside the AOI); urban maps contain only {0, 1} + 255, probabilities only [0, 1] +
     -9999. The files are copied byte-identically (SHA-256 checked) into Final_Products/; each urban map gets a
     .tif.aux.xml colour table and category names (0 = non-urban, 1 = urban, 255 = NoData).
  2. Tables/Final_Summary.xlsx: one sheet per topic, built from the step tables (no new numbers).

Outputs: Final_Products/*.tif (+ .tif.aux.xml), Final_Products/checksums.csv, Tables/Final_Summary.xlsx

Run:  C:/Users/DELL/anaconda3/python.exe scripts/36_final_products.py
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("comp2003", ROOT / "scripts" / "03_composite2003_features.py")
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)
OUT_DIR = ROOT / "Final_Products"
URBAN = {"Safaga_Urban_2003_Final.tif": "2003/Safaga_Urban_2003_Final.tif",
         "Safaga_Urban_2014_Final.tif": "2014/Safaga_Urban_2014_Final.tif",
         "Safaga_Urban_2025_Observed.tif": "2025/Safaga_Urban_2025_Observed.tif",
         "Safaga_Urban_2025_Predicted.tif": "2025/Safaga_Urban_2025_Predicted.tif",
         "Safaga_Urban_2035_Predicted.tif": "2035/Safaga_Urban_2035_Predicted.tif",
         "Safaga_Urban_2035_Compact.tif": "2035/Safaga_Urban_2035_Compact.tif",
         "Safaga_Urban_2035_Planned.tif": "2035/Safaga_Urban_2035_Planned.tif"}
PROB = {"Safaga_GrowthProbability_2003_2014.tif": "Model/Safaga_PRF_2003_2014.tif",
        "Safaga_GrowthProbability_2014_2025.tif": "Model/Safaga_PRF_2014_2025.tif",
        "Safaga_GrowthProbability_2025_2035.tif": "2035/Safaga_GrowthProbability_2025_2035.tif"}
AUX = """<PAMDataset>
  <PAMRasterBand band="1">
    <ColorInterp>Palette</ColorInterp>
    <CategoryNames>
{cats}
    </CategoryNames>
    <ColorTable>
{entries}
    </ColorTable>
  </PAMRasterBand>
</PAMDataset>
"""
SHEETS = {
    "Classification_CV": ["15_sensitivity_2003.csv", "14_model_A3b_2003.csv", "22_cv_2014.csv", "22_model_2014.csv",
                          "30_cv_2025.csv", "30_model_2025.csv"],
    "Urban_areas": ["16_urban_area_2003_Final.csv", "30_urban_area_2003_2014_2025.csv", "34_predicted_2035_summary.csv",
                    "35_scenarios_2035.csv"],
    "Growth": ["23_urban_area_change_2003_2014.csv", "24_growth_2003_2014.csv", "27_leapfrog_2003_2014.csv",
               "33_leapfrog_2014_2025.csv"],
    "RF_growth_model": ["26_rf_cv_2003_2014.csv", "26_rf_importance_2003_2014.csv", "33_rf_cv_2014_2025.csv",
                        "33_rf_importance_2014_2025.csv", "25_driver_correlations_2003.csv"],
    "CA_calibration": ["27_ca_selected.csv", "27_ca_calibration_grid.csv", "27b_regional_demand_sensitivity.csv",
                       "27b_regional_demand_decision.csv", "33_ca_selected_2014_2025.csv",
                       "33_ca_calibration_grid_2014_2025.csv"],
    "Validation_2025": ["32_validation_2025.csv", "32_validation_multires_2025.csv", "32_validation_by_zone_2025.csv"],
    "Scenarios_2035": ["35_scenarios_2035.csv", "34_predicted_2035_summary.csv"],
}


def aux_xml():
    colours = {0: (235, 235, 225, 255), 1: (214, 40, 40, 255), 255: (0, 0, 0, 0)}
    entries = "\n".join(f'      <Entry c1="{c[0]}" c2="{c[1]}" c3="{c[2]}" c4="{c[3]}" />'
                        for c in (colours.get(i, (0, 0, 0, 0)) for i in range(256)))
    names = {0: "Non-urban", 1: "Urban", 255: "NoData"}
    cats = "\n".join(f"      <Category>{names.get(i, '')}</Category>" for i in range(256))
    return AUX.format(cats=cats, entries=entries)


def main():
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    with rasterio.open(ROOT / URBAN["Safaga_Urban_2014_Final.tif"]) as src:
        aoi_mask = src.read(1) != 255
    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    print("[1/2] Final products: grid check, values, byte-identical copy")
    for group, items in (("urban", URBAN), ("probability", PROB)):
        for name, rel in items.items():
            src_path = ROOT / rel
            with rasterio.open(src_path) as src:
                names, dtype, nodata = list(src.descriptions), src.dtypes[0], src.nodata
            with contextlib.redirect_stdout(io.StringIO()):
                arr = c3.check_export(src_path, names, dtype, nodata, grid, aoi_mask)[0]
            v = arr[aoi_mask]
            ok = (set(np.unique(v).tolist()) <= {0, 1} and nodata == 255) if group == "urban" else \
                 (v.min() >= 0 and v.max() <= 1 and nodata == -9999)
            dst = OUT_DIR / name
            shutil.copyfile(src_path, dst)
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            ok &= sha == hashlib.sha256(src_path.read_bytes()).hexdigest()
            if group == "urban":
                (OUT_DIR / f"{name}.aux.xml").write_text(aux_xml(), encoding="utf-8")
            print(f"    {'PASS' if ok else 'FAIL'}  {name} <- {rel} ({dtype}, NoData {nodata:g}"
                  + (f", urban {int((v == 1).sum()) * 900 / 1e6:.2f} km2)" if group == "urban" else f", range {v.min():.3f}-{v.max():.3f})"))
            if not ok:
                c3.stop(f"Check failed for {rel}.")
            rows.append([name, rel, "EPSG:32636", 30, grid["ncols"], grid["nrows"], dtype, nodata, sha])
    pd.DataFrame(rows, columns=["file", "source", "crs", "pixel_m", "ncols", "nrows", "dtype", "nodata", "sha256"]) \
        .to_csv(OUT_DIR / "checksums.csv", index=False, lineterminator="\n")

    print("\n[2/2] Tables/Final_Summary.xlsx")
    xlsx = ROOT / "Tables" / "Final_Summary.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        for sheet, files in SHEETS.items():
            r = 0
            for f in files:
                df = pd.read_csv(ROOT / "Tables" / f)
                pd.DataFrame([[f"Source: Tables/{f}"]]).to_excel(writer, sheet_name=sheet, startrow=r, index=False, header=False)
                df.to_excel(writer, sheet_name=sheet, startrow=r + 1, index=False)
                r += len(df) + 3
            print(f"  {sheet}: {len(files)} tables")
    print(f"  saved: {c3.rel(xlsx)}")


if __name__ == "__main__":
    main()
