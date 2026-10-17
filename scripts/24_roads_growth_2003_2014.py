"""
Step 24 - Road rule and the 2003-2014 growth layer (approved rules, CLAUDE.md; no drivers yet).

Safaga Urban Growth Modeling (MSc thesis).

Road rule (approved, with the approved last correction): road pixels R_t = urban pixels of the frozen map U_t
that a binary opening of U_t with a 3x3 square removes (features < 90 m wide) AND that belong to an
8-connected component of such narrow pixels whose bounding-box diagonal (pixel extents x 30 m) is >= 300 m
AND whose 7x7 (210 m) window has an urban share <= 30% (a straight 2-pixel line fills 14/49 = 29%).
Frozen maps are not modified.
Growth_2003_2014 = U14 AND NOT U03 AND NOT R14.
Calibration domain = civilian (restricted special-use area excluded; internal mask = the Step 16 rectangle
extended by the north-west part identified by the author) AND NOT U03 (incl. the persistence pixels) AND
NOT R14. Civilian figures here supersede those of Steps 16, 22 and 23 (smaller provisional mask).

Outputs (EPSG:32636, 30 m master grid; 255 = NoData outside the AOI):
  Drivers/Safaga_roads_2003.tif, Drivers/Safaga_roads_2014.tif      1 = road, 0 = not road
  Model/Safaga_Growth_2003_2014.tif                                  1 = growth, 0 = no growth
  Model/Safaga_CalibDomain_2003_2014.tif                             1 = calibration domain, 0 = excluded
  Tables/24_growth_2003_2014.csv
  2014/quicklooks/24_growth_roads_2003_2014.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/24_roads_growth_2003_2014.py [--overwrite]
"""

import argparse
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import binary_opening, find_objects, label, uniform_filter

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
c3 = s16.step3
MAPS = {"2003": ROOT / "2003" / "Safaga_Urban_2003_Final.tif", "2014": ROOT / "2014" / "Safaga_Urban_2014_Final.tif"}
ROADS = {"2003": ROOT / "Drivers" / "Safaga_roads_2003.tif", "2014": ROOT / "Drivers" / "Safaga_roads_2014.tif"}
GROWTH_TIF = ROOT / "Model" / "Safaga_Growth_2003_2014.tif"
DOMAIN_TIF = ROOT / "Model" / "Safaga_CalibDomain_2003_2014.tif"
TABLE_CSV = ROOT / "Tables" / "24_growth_2003_2014.csv"
FEAT_TIF = ROOT / "2014" / "Safaga_feat2014.tif"
QL_PNG = ROOT / "2014" / "quicklooks" / "24_growth_roads_2003_2014.png"
PIXEL, PIXEL_AREA, NODATA = 30, 900.0, 255
MIN_LENGTH_M = 300.0
DENSITY_WINDOW, MAX_URBAN_SHARE = 7, 0.30          # approved correction (last change to the rule)
# Internal mask of the restricted special-use area (never displayed or labelled): Step 16 rectangle plus the
# north-west part identified by the author. The coordinates are read from local/restricted_area.json (not published).
local_config = load("local_config", ROOT / "scripts" / "local_config.py")


def __getattr__(name):
    # RESTRICTED_BOXES is read only when a script actually uses it (Steps 25-35 use s24.RESTRICTED_BOXES).
    if name == "RESTRICTED_BOXES":
        return local_config.restricted_boxes()
    raise AttributeError(name)


ZONES = (("South", -np.inf, 2956000.0), ("City", 2956000.0, 2962000.0), ("North-resorts", 2962000.0, np.inf))
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
URBAN_C, NEW_C = "#2a78d6", "#eb6834"


def roads(u):
    """Approved road rule: narrow (removed by a 3x3 opening), linear (component diagonal >= 300 m) and
    crossing open land (urban share <= 30% in the 7x7 window)."""
    narrow = u & ~binary_opening(u, structure=np.ones((3, 3), bool))
    lab, _ = label(narrow, structure=np.ones((3, 3), bool))
    r = np.zeros(u.shape, bool)
    for i, sl in enumerate(find_objects(lab), 1):
        if math.hypot((sl[0].stop - sl[0].start) * PIXEL, (sl[1].stop - sl[1].start) * PIXEL) >= MIN_LENGTH_M:
            r[sl] |= lab[sl] == i
    share = uniform_filter(u.astype("float64"), size=DENSITY_WINDOW, mode="constant", cval=0.0)
    return r & (share <= MAX_URBAN_SHARE + 1e-9), narrow


def write(path, mask, aoi_mask, grid, tags, overwrite):
    arr = np.where(aoi_mask, mask.astype("uint8"), NODATA)[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    c3.write_raster_guarded(path, arr, [path.stem.replace("Safaga_", "")], "uint8", NODATA, grid, tags, overwrite)
    with contextlib.redirect_stdout(io.StringIO()):
        back = c3.check_export(path, [path.stem.replace("Safaga_", "")], "uint8", NODATA, grid, aoi_mask)[0]
    ok = np.array_equal(back, arr[0]) and set(np.unique(back[aoi_mask]).tolist()) <= {0, 1}
    print(f"    {'PASS' if ok else 'FAIL'}  grid check and values {{0, 1}}: {c3.rel(path)}")
    if not ok:
        c3.stop(f"Check failed for {c3.rel(path)}.")


def main():
    parser = argparse.ArgumentParser(description="Step 24: road rule and growth 2003-2014.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    b = grid["bounds"]
    u = {}
    for year, path in MAPS.items():
        with rasterio.open(path) as src:
            a = src.read(1)
        u[year] = a == 1
    with rasterio.open(MAPS["2003"]) as src:
        aoi_mask = src.read(1) != NODATA
    rr, cc = np.mgrid[0:aoi_mask.shape[0], 0:aoi_mask.shape[1]]
    px, py = b["xmin"] + (cc + 0.5) * PIXEL, b["ymax"] - (rr + 0.5) * PIXEL
    restricted = np.zeros(aoi_mask.shape, bool)
    for rb in local_config.restricted_boxes():
        restricted |= (px >= rb[0]) & (px <= rb[1]) & (py >= rb[2]) & (py <= rb[3])
    civil = aoi_mask & ~restricted
    km2 = lambda m: round(float(m.sum()) * PIXEL_AREA / 1e6, 4)  # noqa: E731

    print("[1/3] Road rule (3x3 opening + linear component >= 300 m + urban share <= 30% in 7x7) on the frozen maps")
    r, narrow = {}, {}
    for year in MAPS:
        r[year], narrow[year] = roads(u[year])
        print(f"  {year}: urban {km2(u[year])} km2 | narrow (< 90 m wide) {km2(narrow[year])} | roads R{year[2:]} "
              f"{km2(r[year])} km2 ({km2(r[year] & civil)} civilian)")

    print("\n[2/3] Growth 2003-2014 and calibration domain")
    raw = u["2014"] & ~u["2003"]
    growth = raw & ~r["2014"]
    domain = civil & ~u["2003"] & ~r["2014"]
    persist = u["2003"] & ~u["2014"]
    rows = [["urban 2003 (frozen), total / civilian (km2)", km2(u["2003"]), km2(u["2003"] & civil)],
            ["urban 2014 (frozen), total / civilian (km2)", km2(u["2014"]), km2(u["2014"] & civil)],
            ["R03 roads, total / civilian (km2)", km2(r["2003"]), km2(r["2003"] & civil)],
            ["R14 roads, total / civilian (km2)", km2(r["2014"]), km2(r["2014"] & civil)],
            ["raw growth U14 AND NOT U03, total / civilian (km2)", km2(raw), km2(raw & civil)],
            ["  of which R14 road pixels, total / civilian (km2)", km2(raw & r["2014"]), km2(raw & r["2014"] & civil)],
            ["growth U14 AND NOT U03 AND NOT R14, total / civilian (km2)", km2(growth), km2(growth & civil)],
            ["growth pixels, total / civilian", int(growth.sum()), int((growth & civil).sum())],
            ["persistence pixels (U03 AND NOT U14), excluded (km2)", km2(persist), km2(persist & civil)],
            ["calibration domain (civilian, not U03, not R14) (km2)", "", km2(domain)],
            ["growth share of the calibration domain (%)", "", round(100 * (growth & domain).sum() / domain.sum(), 2)]]
    for z, lo, hi in ZONES:
        zm = (py >= lo) & (py < hi)
        rows.append([f"growth {z}, total / civilian (km2)", km2(growth & zm), km2(growth & civil & zm)])
    for r_ in rows:
        print(f"  {r_[0]:<62}{str(r_[1]):>10}{str(r_[2]):>10}")
    c3.write_bytes_guarded(TABLE_CSV, c3.csv_bytes(["item", "total", "civilian"], rows), args.overwrite)
    tags = {"RULE": "road = urban pixel removed by a 3x3 binary opening AND in an 8-connected narrow component with "
                    "bounding-box diagonal >= 300 m AND urban share <= 30% in its 7x7 window (CLAUDE.md)",
            "SCRIPT": "scripts/24_roads_growth_2003_2014.py"}
    print()
    for year in MAPS:
        write(ROADS[year], r[year], aoi_mask, grid, {**tags, "SOURCE": MAPS[year].name}, args.overwrite)
    write(GROWTH_TIF, growth, aoi_mask, grid, {**tags, "DEFINITION": "U14 AND NOT U03 AND NOT R14"}, args.overwrite)
    write(DOMAIN_TIF, domain, aoi_mask, grid, {**tags, "DEFINITION": "civilian AND NOT U03 AND NOT R14"}, args.overwrite)

    print("\n[3/3] Quicklook")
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
    lays = [(u["2003"] & civil, URBAN_C, 0.55, f"urban 2003, civilian ({km2(u['2003'] & civil)} km2)"),
            (growth & civil, NEW_C, 0.95, f"growth 2003-2014, civilian ({km2(growth & civil)} km2)"),
            (r["2014"] & civil, INK, 0.9, f"R14 road pixels, civilian ({km2(r['2014'] & civil)} km2)")]
    ov = np.zeros(aoi_mask.shape + (4,))
    for mask, color, alpha, _ in lays:
        ov[mask] = matplotlib.colors.to_rgba(color, alpha)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(19, 8.2), dpi=140, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [0.62, 1, 0.9, 1]})
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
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
    fig.suptitle("Safaga growth 2003 -> 2014 after the road rule (civilian domain). Background: 2014 Landsat composite",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    c3.write_bytes_guarded(QL_PNG, buf.getvalue(), args.overwrite)
    print("\nSTEP 24 COMPLETE (roads and growth layer; no drivers computed).")


if __name__ == "__main__":
    main()
