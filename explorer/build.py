"""Build a self-contained viewer from the civilian display layers produced by Step 66."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRID = json.loads((ROOT / "Model/grid_config.json").read_text())
SCENARIOS = ("BAU", "Compact", "Planned")


def load(directory, stem):
    paths = list(directory.rglob(stem + ".tif"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {stem}.tif, found {len(paths)}")
    with rasterio.open(paths[0]) as src:
        if (src.shape != (GRID["nrows"], GRID["ncols"]) or
                src.crs.to_string() != GRID["crs"] or
                list(src.transform)[:6] != GRID["crsTransform"]):
            raise ValueError(f"Incompatible reference grid in {stem}")
        return src.read()


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build(folder):
    hist = json.loads((ROOT / "Revision_TerrainRule/38_terrain_rule_numbers.json").read_text())
    models = [json.loads((ROOT / f"Revision_TerrainDrivers/63_numbers_M{i}.json").read_text())
              for i in range(3)]
    m2 = models[2]
    metrics = [m["validation"]["full|RF-CA"] for m in models]
    data = dict(maps={}, scores=[m["FoM"] for m in metrics],
                validation=metrics[2], importance=[m2[k]["importance"] for k in ("rf1", "rf2")])
    # The only spatial inputs are presentation rasters. Encode just the drawn classes.
    def add(key, layer, count, zones, **extra):
        active = np.isin(layer, (1, 2, 3))
        if int(active.sum()) != count:
            raise ValueError(f"Cell count mismatch for {key}")
        data["maps"][key] = dict(image=png(np.where(active, layer, 0).astype("uint8")),
                                 cells=count, zones=zones, **extra)

    for y in (2003, 2014, 2025):
        layer = load(folder, f"Urban_{y}_civilian")[0]
        zones = [round(hist[f"civil_{y}_{k}"] * .0009, 2)
                 for k in ("South", "City", "North-resorts")]
        add(str(y), layer, hist[f"civil_{y}"], zones)
    baseline = layer == 1
    extent = layer != 255
    previous = {}
    for y in (2035, 2045):
        with (ROOT / str(y) / f"{y}_scenarios_M2_final.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            sc = row["scenario"]
            layer = load(folder, f"Scenario_{sc}_{y}")[0]
            if not np.array_equal(layer == 1, baseline):
                raise ValueError("Inconsistent 2025 baseline")
            if y == 2045 and not np.array_equal(previous[sc], layer == 2):
                raise ValueError("2035 allocation changed in chained forecast")
            previous[sc] = layer == 2
            growth = int(row["new_growth_px"])
            if int((layer == (2 if y == 2035 else 3)).sum()) != growth:
                raise ValueError("Growth count mismatch")
            add(str(y) + sc, layer, int(row["civilian_px"]),
                [float(row[k + "_km2"]) for k in ("South", "City", "North_resorts")],
                net=float(row["net_demand_civilian_km2"]), growth=growth,
                wadi=int(row["growth_in_wadi_zone_px"]),
                coast=int(row["growth_in_200m_shore_setback_px"]),
                slope=int(row["growth_on_slope_gt_8.08deg_px"]),
                patches=int(row["new_patches"]), infill=float(row["infill_pct"]))
    # Use one stylized, monochrome Landsat backdrop to keep comparisons consistent.
    rgb = load(folder, "TrueColor_2025_RGB").astype(float)
    gray = np.clip((rgb.mean(axis=0) - 25) / 230, 0, 1)
    terrain = np.stack([23 + 78*gray, 41 + 72*gray, 49 + 62*gray], axis=-1)
    terrain[~extent] = (10, 36, 49)
    data["backdrop"] = png(terrain.astype("uint8"))
    html = (HERE / "template.html").read_text(encoding="utf8")
    (ROOT / "docs/explorer.html").write_bytes(
        html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))).encode("utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Step 66 ArcGIS_Pro_Chapter5 directory")
    build(parser.parse_args().folder)
