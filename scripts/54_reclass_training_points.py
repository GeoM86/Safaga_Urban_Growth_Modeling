"""
Step R3a (reclassification) - Training points per year and the blind labelling sheets (KML + CSV).

Safaga Urban Growth Modeling (MSc thesis). Protocol: Revision_Reclassification/00_protocol.md, section 4
(committed 2761e74). Inputs fixed by R1 / R2 (d3a717f, 4678694). No label is read and no model is run here.

Strata (section 4.1; each pixel takes the FIRST matching stratum; layers only place points, labels come only from
the imagery):
  excluded  restricted special-use area (internal mask of scripts/24) - no training point
  W   MNDWI > T_w(t) and SRTM elevation <= E_sea(t), anywhere on the master grid      quota  20
  Q   <= 500 m from the southern quay (593450, 2953400)                                quota  30
  RB  ring-road box x 587.6-590.7 km, y 2958.8-2961.8 km                               quota  40
  GP  grey plain x 590.4-593.0 km, y 2956.0-2959.4 km                                  quota  40
  KC  road-rule pixels of year t OR year-t desert-road removed OR year-t clean-up removed quota  40
  TR  terrain mask in {1, 2}                                                           quota  40
  VG  NDVI > T_v(t)                                                                    quota  40
  SB  SRTM elevation <= E_sea(t)                                                       quota  40
  US / UC / UN  old frozen map of year t = 1; y < 2956 / 2956-2962 / >= 2962 km        quota  90 / 270 / 90
  OT  the rest of the AOI                                                              quota 110      total 850
All strata except W are AOI-only. Box tests use pixel centres.

Sampling (section 4.2): numpy default_rng(42) per year; strata in the order W, Q, RB, GP, KC, TR, VG, SB, US, UN, UC,
OT; random permutation of each stratum's pixels; a pixel is accepted if it is >= 3 pixels (Chebyshev, >= 90 m) from
every accepted point of the year; shortfalls are reported, not filled.
Delivery (section 4.3): all points of the year in one list, shuffled with a separate default_rng(42), codes
T<yy>-0001 ... in shuffled order; the KML shows only the code + the 30 x 30 m pixel footprint; the CSV has the code
column pre-filled; the key (code -> stratum, coordinates) is written to Samples/keys/.

Outputs (Revision_Reclassification/):
  Samples/training_<t>_R3a.kml, Samples/training_<t>_R3a_labels.csv     (for the author)
  Samples/keys/training_<t>_R3a_key.csv                                  (NOT opened before the labels are in)
  Tables/R3a_training_allocation.csv                                     (eligible pixels, quota, selected per stratum)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/54_reclass_training_points.py [--overwrite]
"""

import argparse
import csv
import importlib.util
import io
import json
import re
from pathlib import Path

import ee
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c3 = load("comp2003", ROOT / "scripts" / "03_composite2003_features.py")
OUT = ROOT / "Revision_Reclassification"
SAMPLES, KEYS = OUT / "Samples", OUT / "Samples" / "keys"
YEARS = ("2003", "2014", "2025")
SEED = 42
SPACING_PX = 3                                            # Chebyshev >= 3 pixels = >= 90 m between pixel centres

OLD_MAP = {"2003": ROOT / "2003" / "Safaga_Urban_2003_Final.tif",
           "2014": ROOT / "2014" / "Safaga_Urban_2014_Final.tif",
           "2025": ROOT / "2025" / "Safaga_Urban_2025_Observed.tif"}
THRESH_CSV = {"2003": ROOT / "Tables" / "04_seed_thresholds.csv",
              "2014": ROOT / "Tables" / "19_seed_thresholds_2014.csv",
              "2025": ROOT / "Tables" / "29c_seed_thresholds_2025.csv"}
YEAR_BIT = {"2003": 1, "2014": 2, "2025": 4}              # bit of year t in the Step 40 / 41 removed-pixel layers
ROADS = ROOT / "Drivers" / "Safaga_roads_{}.tif"
DESERT_ROADS = ROOT / "Revision_DesertRoads" / "Safaga_DesertRoadRemoved.tif"
CLEANUP = ROOT / "Revision_Cleanup" / "Safaga_CleanupRemoved.tif"      # bits 1/2/4 rule 1, 8/16/32 rule 2
TERRAIN = ROOT / "Revision_TerrainRule" / "Safaga_TerrainMask.tif"

# Internal mask of the restricted special-use area = scripts/24 RESTRICTED_BOXES (verified against the sources below).
_lc_spec = importlib.util.spec_from_file_location("local_config", ROOT / "scripts" / "local_config.py")
_local_config = importlib.util.module_from_spec(_lc_spec)
_lc_spec.loader.exec_module(_local_config)
RESTRICTED_BOXES = _local_config.restricted_boxes()   # internal mask, read from local/restricted_area.json (not published)
RB_BOX = (587600.0, 590700.0, 2958800.0, 2961800.0)
GP_BOX = (590400.0, 593000.0, 2956000.0, 2959400.0)
QUAY_XY, QUAY_R = (593450.0, 2953400.0), 500.0
ZONE_SOUTH_MAX, ZONE_CITY_MAX = 2956000.0, 2962000.0

PRIORITY = ["W", "Q", "RB", "GP", "KC", "TR", "VG", "SB", "US", "UC", "UN", "OT"]   # first match wins
ORDER = ["W", "Q", "RB", "GP", "KC", "TR", "VG", "SB", "US", "UN", "UC", "OT"]      # sampling order
QUOTA = {"W": 20, "Q": 30, "RB": 40, "GP": 40, "KC": 40, "TR": 40, "VG": 40, "SB": 40,
         "US": 90, "UC": 270, "UN": 90, "OT": 110}
STRATUM_NAME = {"W": "water", "Q": "phosphate quay", "RB": "ring-road box", "GP": "grey plain",
                "KC": "known commission (roads / clean-up)", "TR": "terrain (massifs + low hills)",
                "VG": "vegetation", "SB": "sabkha / coastal flat", "US": "old urban South",
                "UC": "old urban City", "UN": "old urban North-resorts", "OT": "other"}


def verify_restricted():
    """The internal mask (local/restricted_area.json) must hold the Step 16 box plus the Step 24 extension."""
    if len(RESTRICTED_BOXES) < 2:
        c3.stop("local/restricted_area.json must list the Step 16 box and the Step 24 extension.")


def thresholds(year):
    rows = {r["parameter"]: r["value"] for r in csv.DictReader(THRESH_CSV[year].open(encoding="utf-8"))}
    return float(rows["T_w"]), float(rows["T_v"]), float(rows["E_sea"])


def read1(path):
    with rasterio.open(path) as src:
        return src.read(1)


def strata(year, grid, aoi_mask, elevation, px, py):
    """Stratum code per pixel ('' = excluded / outside), plus the eligible-pixel counts."""
    t_w, t_v, e_sea = thresholds(year)
    with rasterio.open(OUT / year / f"Safaga_feat{year}_R2.tif") as src:
        names = list(src.descriptions)
        mndwi, ndvi = src.read(names.index("MNDWI") + 1), src.read(names.index("NDVI") + 1)
    in_box = lambda b: (px >= b[0]) & (px <= b[1]) & (py >= b[2]) & (py <= b[3])    # noqa: E731
    restricted = np.zeros(aoi_mask.shape, bool)
    for b in RESTRICTED_BOXES:
        restricted |= in_box(b)
    bit = YEAR_BIT[year]
    old = read1(OLD_MAP[year]) == 1
    tests = {
        "W": (mndwi > t_w) & (elevation <= e_sea),
        "Q": aoi_mask & (np.hypot(px - QUAY_XY[0], py - QUAY_XY[1]) <= QUAY_R),
        "RB": aoi_mask & in_box(RB_BOX),
        "GP": aoi_mask & in_box(GP_BOX),
        "KC": aoi_mask & ((read1(Path(str(ROADS).format(year))) == 1)
                          | ((read1(DESERT_ROADS) & bit) > 0)
                          | ((read1(CLEANUP) & (bit | bit << 3)) > 0)),
        "TR": aoi_mask & np.isin(read1(TERRAIN), (1, 2)),
        "VG": aoi_mask & (ndvi > t_v),
        "SB": aoi_mask & (elevation <= e_sea),
        "US": aoi_mask & old & (py < ZONE_SOUTH_MAX),
        "UC": aoi_mask & old & (py >= ZONE_SOUTH_MAX) & (py < ZONE_CITY_MAX),
        "UN": aoi_mask & old & (py >= ZONE_CITY_MAX),
        "OT": aoi_mask.copy(),
    }
    label = np.full(aoi_mask.shape, "", dtype="<U2")
    free = ~restricted
    for code in PRIORITY:
        hit = free & tests[code]
        label[hit] = code
        free &= ~hit
    return label, (t_w, t_v, e_sea)


def sample(label, rng):
    """Greedy random sampling with the >= 90 m Chebyshev spacing across all strata of the year."""
    nrows, ncols = label.shape
    blocked = np.zeros(label.shape, bool)
    points, report = [], []
    for code in ORDER:
        cells = np.flatnonzero(label.ravel() == code)
        perm = rng.permutation(cells)
        n = 0
        for flat in perm:
            if n == QUOTA[code]:
                break
            r, c = divmod(int(flat), ncols)
            if blocked[r, c]:
                continue
            blocked[max(r - SPACING_PX + 1, 0):r + SPACING_PX, max(c - SPACING_PX + 1, 0):c + SPACING_PX] = True
            points.append((code, r, c))
            n += 1
        report.append((code, int(cells.size), QUOTA[code], n))
    return points, report


def footprint_lonlat(x, y, to_wgs):
    ring = [(x - 15, y - 15), (x + 15, y - 15), (x + 15, y + 15), (x - 15, y + 15), (x - 15, y - 15)]
    return [to_wgs.transform(a, b) for a, b in ring]


def kml_text(year, rows):
    marks = []
    for r in rows:
        ring = " ".join(f"{lon:.8f},{lat:.8f},0" for lon, lat in r["ring"])
        marks.append(f"""    <Placemark>
      <name>{r['code']}</name>
      <LookAt><longitude>{r['lon']:.8f}</longitude><latitude>{r['lat']:.8f}</latitude><altitude>0</altitude><heading>0</heading><tilt>0</tilt><range>250</range></LookAt>
      <styleUrl>#pt</styleUrl>
      <MultiGeometry>
        <Point><coordinates>{r['lon']:.8f},{r['lat']:.8f},0</coordinates></Point>
        <Polygon><outerBoundaryIs><LinearRing><coordinates>{ring}</coordinates></LinearRing></outerBoundaryIs></Polygon>
      </MultiGeometry>
    </Placemark>""")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Safaga training points {year} (R3a)</name>
    <Style id="pt">
      <IconStyle><scale>0.45</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon><hotSpot x="0.5" y="0.5" xunits="fraction" yunits="fraction"/></IconStyle>
      <LabelStyle><scale>0.8</scale></LabelStyle>
      <LineStyle><color>ff00ffff</color><width>2</width></LineStyle>
      <PolyStyle><fill>0</fill><outline>1</outline></PolyStyle>
    </Style>
    <Folder>
      <name>training {year} - {len(rows)} points (30 x 30 m pixel squares)</name>
{chr(10).join(marks)}
    </Folder>
  </Document>
</kml>
"""


def write_text(path, text, overwrite, encoding="utf-8"):
    data = text.encode(encoding)
    c3.write_bytes_guarded(path, data, overwrite)


def main():
    parser = argparse.ArgumentParser(description="Step R3a: training points and blind labelling sheets.")
    parser.add_argument("--overwrite", action="store_true",
                        help="deliberately replace existing outputs that differ from the new result")
    args = parser.parse_args()
    for d in (SAMPLES, KEYS, OUT / "Tables"):
        d.mkdir(parents=True, exist_ok=True)
    verify_restricted()

    grid = json.loads(c3.GRID_JSON.read_text(encoding="utf-8"))
    import geopandas as gpd
    aoi = gpd.read_file(c3.AOI_GPKG).geometry.iloc[0]
    try:
        ee.Initialize(project=c3.EE_PROJECT)
    except Exception as exc:  # authentication / network problems are reported, not hidden
        c3.stop(f"Earth Engine initialization failed: {exc}")
    aoi_mask, _ = c3.aoi_pixels(aoi, grid)
    # SRTM elevation on the full master grid (Step 3 method: toFloat, bilinear) - the R2 stack has no Elevation.
    elevation = c3.fetch_on_grid(ee.Image(c3.DEM_ID).select("elevation").toFloat().resample("bilinear"), grid)[0]
    with rasterio.open(ROOT / "2003" / "Safaga_feat2003.tif") as src:          # consistency with the old stack
        old_elev = src.read(src.descriptions.index("Elevation") + 1)
    if not np.array_equal(elevation[aoi_mask], old_elev[aoi_mask]):
        c3.stop("SRTM elevation differs from the Elevation band of the old 2003 stack.")
    print("  PASS  SRTM elevation on the full grid = old Elevation band inside the AOI")

    t = grid["crsTransform"]
    cols, rows_ = np.meshgrid(np.arange(grid["ncols"]), np.arange(grid["nrows"]))
    px, py = t[2] + t[0] * (cols + 0.5), t[5] + t[4] * (rows_ + 0.5)
    to_wgs = Transformer.from_crs(grid["crs"], "EPSG:4326", always_xy=True)

    alloc = []
    for year in YEARS:
        label, (t_w, t_v, e_sea) = strata(year, grid, aoi_mask, elevation, px, py)
        points, report = sample(label, np.random.default_rng(SEED))
        order = np.random.default_rng(SEED).permutation(len(points))         # shuffle across strata
        yy = year[2:]
        recs = []
        for k, i in enumerate(order, 1):
            code, r, c = points[i]
            x, y = float(px[r, c]), float(py[r, c])
            lon, lat = to_wgs.transform(x, y)
            recs.append({"code": f"T{yy}-{k:04d}", "stratum": code, "row": r, "col": c, "x": x, "y": y,
                         "lon": lon, "lat": lat, "in_aoi": int(aoi_mask[r, c]),
                         "ring": footprint_lonlat(x, y, to_wgs)})
        # spacing self-check over the final list
        rc = np.array([[p["row"], p["col"]] for p in recs])
        dmin = min(int(np.max(np.abs(rc[i] - rc[j]))) for i in range(len(rc)) for j in range(i + 1, len(rc)))
        print(f"\n=== {year}: T_w {t_w}, T_v {t_v}, E_sea {e_sea} | {len(recs)} points | "
              f"min Chebyshev spacing {dmin} px ({'PASS' if dmin >= SPACING_PX else 'FAIL'})")
        if dmin < SPACING_PX:
            c3.stop("Spacing rule violated.")
        print(f"  {'stratum':<6} {'eligible px':>11} {'quota':>6} {'selected':>9} {'shortfall':>9}")
        for code, n_elig, quota, n_sel in sorted(report, key=lambda r: PRIORITY.index(r[0])):
            print(f"  {code:<6} {n_elig:>11,} {quota:>6} {n_sel:>9} {quota - n_sel:>9}")
            alloc.append([year, code, STRATUM_NAME[code], n_elig, quota, n_sel, quota - n_sel])

        write_text(SAMPLES / f"training_{year}_R3a.kml", kml_text(year, recs), args.overwrite)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["code", "label", "image_source", "image_date", "notes"])
        w.writerows([[p["code"], "", "", "", ""] for p in recs])
        write_text(SAMPLES / f"training_{year}_R3a_labels.csv", buf.getvalue(), args.overwrite, "utf-8-sig")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["code", "stratum", "row", "col", "x", "y", "lon", "lat", "in_aoi"])
        w.writerows([[p["code"], p["stratum"], p["row"], p["col"], f"{p['x']:.0f}", f"{p['y']:.0f}",
                      f"{p['lon']:.8f}", f"{p['lat']:.8f}", p["in_aoi"]] for p in recs])
        write_text(KEYS / f"training_{year}_R3a_key.csv", buf.getvalue(), args.overwrite)

    c3.write_bytes_guarded(OUT / "Tables" / "R3a_training_allocation.csv", c3.csv_bytes(
        ["year", "stratum", "stratum_name", "eligible_pixels", "quota", "selected", "shortfall"], alloc),
        args.overwrite)
    print("\nSTEP R3a COMPLETE (points and blind sheets; no labels read, no model run).")


if __name__ == "__main__":
    main()
