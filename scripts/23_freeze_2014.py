"""
Step 23 - Freeze the 2014 urban map and summarise the 2003 -> 2014 change (pre-registered rules).

Safaga Urban Growth Modeling (MSc thesis).

  1. Safaga_Urban_2014_Final.tif = the Step 22 map with unchanged pixels and a FROZEN status (decision (a)).
  2. Urban area 2003 and 2014: pixel count x 900 m2 (primary) and ee.Image.pixelArea() (cross-check); total
     and civilian (excluding the restricted special-use area: internal provisional mask of Step 16).
  3. Change with the pre-registered urban-persistence rule (CLAUDE.md, committed before this step):
     urban 2003 -> non-urban 2014 is treated as "no change" (urban); the pixels affected are reported.
     Raw growth 2003-2014 = urban 2014 AND NOT urban 2003 (before any road handling, which waits for the
     author's approval). The frozen maps are not modified.

Outputs:
  2014/Safaga_Urban_2014_Final.tif
  Tables/23_urban_area_change_2003_2014.csv
  2014/quicklooks/23_change_2003_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/23_freeze_2014.py [--overwrite]
"""

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path

import ee
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s16 = load("freeze2003", ROOT / "scripts" / "16_freeze_2003.py")
s18 = load("comp2014", ROOT / "scripts" / "18_composite2014_features.py")
c3 = s18.c3
SOURCE_TIF = ROOT / "2014" / "Safaga_Urban_2014_provisional.tif"
FINAL_TIF = ROOT / "2014" / "Safaga_Urban_2014_Final.tif"
MAP_2003 = ROOT / "2003" / "Safaga_Urban_2003_Final.tif"
FEAT_TIF = ROOT / "2014" / "Safaga_feat2014.tif"
AREA_CSV = ROOT / "Tables" / "23_urban_area_change_2003_2014.csv"
QL_PNG = ROOT / "2014" / "quicklooks" / "23_change_2003_2014.png"
PIXEL, PIXEL_AREA, URBAN_NODATA = 30, 900.0, 255
ZONES = (("South", -np.inf, 2956000.0), ("City", 2956000.0, 2962000.0), ("North-resorts", 2962000.0, np.inf))
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, NEW_C, KEEP_C = "#2a78d6", "#eb6834", "#86b6ef"


def main():
    parser = argparse.ArgumentParser(description="Step 23: freeze 2014 and the 2003-2014 change summary.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    with contextlib.redirect_stdout(io.StringIO()):
        aoi_mask, _ = c3.aoi_pixels(aoi, grid)

    print("[1/3] Freeze 2014 (decision (a); pixels unchanged)")
    with rasterio.open(SOURCE_TIF) as src:
        tags = src.tags()
    if tags.get("SCRIPT") != "scripts/22_model_2014.py":
        c3.stop("The source is not the Step 22 map.")
    with contextlib.redirect_stdout(io.StringIO()):
        arr = c3.check_export(SOURCE_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)
    tags.update({"STATUS": "FROZEN - 2014 urban map (A3b pipeline); independent accuracy assessment later "
                           "(2003/2014/2025 together), never used to modify it",
                 "SOURCE": "Safaga_Urban_2014_provisional.tif (scripts/22_model_2014.py), pixels unchanged",
                 "SCRIPT": "scripts/23_freeze_2014.py"})
    c3.write_raster_guarded(FINAL_TIF, arr, ["urban"], "uint8", URBAN_NODATA, grid, tags, args.overwrite)
    m14 = c3.check_export(FINAL_TIF, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    with contextlib.redirect_stdout(io.StringIO()):
        m03 = c3.check_export(MAP_2003, ["urban"], "uint8", URBAN_NODATA, grid, aoi_mask)[0]
    if not np.array_equal(m14, arr[0]) or not set(np.unique(m14[aoi_mask]).tolist()) <= {0, 1}:
        c3.stop("Final 2014 map differs from the source or is not 0/1.")

    print("\n[2/3] Urban area and change 2003 -> 2014 (urban-persistence rule pre-registered)")
    with contextlib.redirect_stdout(io.StringIO()):
        parea = c3.fetch_on_grid(ee.Image.pixelArea().toFloat(), grid)[0]
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    rb = s16.RESTRICTED_BOX
    restricted = aoi_mask & (px >= rb[0]) & (px <= rb[1]) & (py >= rb[2]) & (py <= rb[3])
    u03, u14 = (m03 == 1) & aoi_mask, (m14 == 1) & aoi_mask
    persist_rule = u03 & ~u14              # treated as urban in 2014 (no change)
    growth = u14 & ~u03                    # raw growth 2003-2014
    u14p = u14 | u03
    rows = []
    for scope, keep in (("total", aoi_mask), ("civilian", aoi_mask & ~restricted)):
        for zname, zm in [("AOI", aoi_mask)] + [(z, aoi_mask & (py >= lo) & (py < hi)) for z, lo, hi in ZONES]:
            m = zm & keep
            n = {k: int((v & m).sum()) for k, v in (("u03", u03), ("u14", u14), ("u14p", u14p),
                                                    ("persist", persist_rule), ("growth", growth))}
            km = {k: round(v * PIXEL_AREA / 1e6, 4) for k, v in n.items()}
            rows.append([scope, zname, km["u03"], km["u14"], km["u14p"], km["growth"], n["growth"], km["persist"],
                         n["persist"], round(100 * (km["u14p"] - km["u03"]) / km["u03"], 1) if km["u03"] else "",
                         round(float(parea[u03 & m].sum()) / 1e6, 4) if zname == "AOI" else "",
                         round(float(parea[u14p & m].sum()) / 1e6, 4) if zname == "AOI" else ""])
    hdr = ["scope", "zone", "urban_2003_km2", "urban_2014_map_km2", "urban_2014_with_persistence_km2",
           "raw_growth_km2", "raw_growth_pixels", "persistence_rule_km2", "persistence_rule_pixels",
           "change_pct_2003_to_2014_persistence", "pixelArea_2003_km2", "pixelArea_2014_persistence_km2"]
    print(f"  {'scope':<9}{'zone':<15}{'2003':>9}{'2014 map':>10}{'2014+pers':>11}{'growth':>9}{'pers.px':>9}{'chg%':>7}")
    for r in rows:
        print(f"  {r[0]:<9}{r[1]:<15}{r[2]:>9}{r[3]:>10}{r[4]:>11}{r[5]:>9}{r[8]:>9}{str(r[9]):>7}")
    c3.write_bytes_guarded(AREA_CSV, c3.csv_bytes(hdr, rows), args.overwrite)

    print("\n[3/3] Change map")
    with rasterio.open(FEAT_TIF) as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((band - np.percentile(band[aoi_mask], 2)) /
                             (np.percentile(band[aoi_mask], 98) - np.percentile(band[aoi_mask], 2)), 0, 1) for band in f3]
                    + [aoi_mask.astype(float)])
    extent = (b["xmin"] / 1e3, b["xmax"] / 1e3, b["ymin"] / 1e3, b["ymax"] / 1e3)
    nr, nc = np.nonzero(aoi_mask & (py >= 2962000.0))
    zooms = (("Whole AOI", extent), ("City and the plains", (587.6, 595.3, 2955.6, 2962.4)),
             ("South", (591.4, 594.4, 2952.0, 2957.0)),
             ("North-resorts zone", ((b["xmin"] + nc.min() * PIXEL) / 1e3 - 0.2, (b["xmin"] + (nc.max() + 1) * PIXEL) / 1e3 + 0.2,
                                     2962.0, (b["ymax"] - nr.min() * PIXEL) / 1e3 + 0.1)))
    km2 = lambda m: m.sum() * PIXEL_AREA / 1e6  # noqa: E731
    lays = [(u03 & u14, URBAN_C, 0.65, f"urban 2003 and 2014 ({km2(u03 & u14):.2f} km2)"),
            (persist_rule, KEEP_C, 0.9, f"urban 2003, kept urban by the persistence rule ({km2(persist_rule):.2f} km2)"),
            (growth, NEW_C, 0.9, f"raw growth 2003-2014 ({km2(growth):.2f} km2; roads not yet handled)")]
    ov = np.zeros(aoi_mask.shape + (4,))
    for mask, color, alpha, _ in lays:
        ov[mask] = matplotlib.colors.to_rgba(color, alpha)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(19, 8.2), dpi=140, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    for ax, (zname, (zx0, zx1, zy0, zy1)) in zip(axes, zooms):
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        ax.imshow(ov, extent=extent, interpolation="nearest")
        ex, ey = aoi.exterior.xy
        ax.plot(np.asarray(ex) / 1e3, np.asarray(ey) / 1e3, color=INK, lw=0.6)
        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_title(zname, loc="left", color=INK, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7, colors=MUTED)
    fig.legend(handles=[Patch(color=c, alpha=a, label=lab) for _, c, a, lab in lays], loc="lower left",
               bbox_to_anchor=(0.01, -0.02), frameon=False, ncol=3, labelcolor=INK2)
    fig.suptitle("Safaga urban change 2003 -> 2014 (frozen maps; urban-persistence rule). Background: 2014 Landsat "
                 "composite", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 23 COMPLETE: 2014 frozen; change summarised (roads not yet handled).")


if __name__ == "__main__":
    main()
