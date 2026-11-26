"""
Step 66 - ArcGIS Pro package for Chapter 5 (Colab version): every map layer of every chapter figure on the master grid
(EPSG:32636, 30 m), colour maps (.clr) for the class layers, vector frames (shapefiles), true-colour backgrounds, the
figures renamed to the chapter numbering, chart data (CSV) and a guide (README_ArcGIS.md, from
Revision_TerrainDrivers/README_ArcGIS_template.md). The cordon line is provided for reference only (not drawn on result maps).

Display rule kept: the restricted special-use area is an internal modelling mask only; it is never displayed
(urban / growth layers are masked to the civilian domain).

Run:  python scripts/66_arcgis_package.py          -> ArcGIS_Pro_Chapter5/
"""
import csv
import importlib.util
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
s38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s38)
OUT = ROOT / "ArcGIS_Pro_Chapter5"
TD = ROOT / "Revision_TerrainDrivers"
AOI, D = s38.AOI, s38.CIVIL
ADOPTED = (TD / "63_adopted.txt").read_text().strip()
N = {m: json.loads((TD / f"63_numbers_{m}.json").read_text()) for m in ("M0", "M1", "M2")}
MP = {k: v for k, v in np.load(TD / f"63_maps_{ADOPTED}.npz").items()}
WKT = ('PROJCS["WGS_1984_UTM_Zone_36N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,'
       '298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
       'PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",33.0],'
       'PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')
CITY = (588000.0, 595300.0, 2956000.0, 2962400.0)


def geotags(nodata):
    with tifffile.TiffFile(str(ROOT / s38.REF_MAP)) as tf:
        tags = tf.pages[0].tags
        extra = [(c, tags[c].dtype, tags[c].count, tags[c].value, True) for c in (33550, 33922, 34735, 34736, 34737)
                 if c in tags]
    if nodata is not None:
        extra.append((42113, "s", 0, str(nodata), True))
    return extra


def write(rel, arr, nodata, clr=None):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    photometric = "rgb" if arr.ndim == 3 else "minisblack"
    tifffile.imwrite(str(p), arr, compression="zlib", extratags=geotags(nodata), photometric=photometric)
    if clr:
        p.with_suffix(".clr").write_text("\n".join(f"{v} {int(c[1:3], 16)} {int(c[3:5], 16)} {int(c[5:7], 16)}"
                                                 for v, c in clr.items()) + "\n")
    return p


def u8(mask_or_codes, valid=AOI):
    a = np.asarray(mask_or_codes).astype("uint8")
    return np.where(valid, a, 255).astype("uint8")


def f32(a, valid=AOI):
    return np.where(valid, a, -9999.0).astype("float32")


# ------------------------------------------------------------------ shapefile writer (polyline 3 / polygon 5)
def shapefile(rel, shp_type, parts_list, fields):
    """parts_list: list of features, each a list of parts (list of (x, y)); fields: list of (name, values)."""
    base = OUT / rel
    base.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    for parts in parts_list:
        pts = [pt for part in parts for pt in part]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        idx, k = [], 0
        for part in parts:
            idx.append(k)
            k += len(part)
        content = struct.pack("<i4d2i", shp_type, *bbox, len(parts), len(pts)) + \
            struct.pack(f"<{len(parts)}i", *idx) + b"".join(struct.pack("<2d", *p) for p in pts)
        recs.append((content, bbox))
    allb = (min(r[1][0] for r in recs), min(r[1][1] for r in recs), max(r[1][2] for r in recs), max(r[1][3] for r in recs))

    def header(length_words):
        return struct.pack(">7i", 9994, 0, 0, 0, 0, 0, length_words) + struct.pack("<2i", 1000, shp_type) + \
            struct.pack("<4d", *allb) + struct.pack("<4d", 0, 0, 0, 0)
    body, shx, off = b"", b"", 50
    for i, (c, _) in enumerate(recs, 1):
        body += struct.pack(">2i", i, len(c) // 2) + c
        shx += struct.pack(">2i", off, len(c) // 2)
        off += 4 + len(c) // 2
    base.with_suffix(".shp").write_bytes(header(50 + len(body) // 2) + body)
    base.with_suffix(".shx").write_bytes(header(50 + len(shx) // 2) + shx)
    base.with_suffix(".prj").write_text(WKT)
    # dbf (character fields, 80 wide)
    n = len(parts_list)
    hdr = struct.pack("<4BIHH20x", 3, 126, 11, 25, n, 32 + 32 * len(fields) + 1, 1 + 80 * len(fields))
    fd = b"".join(struct.pack("<11sc4xBB14x", nm.encode()[:10].ljust(11, b"\0"), b"C", 80, 0) for nm, _ in fields)
    rows = b"".join(b" " + b"".join(str(vals[i]).encode("utf-8")[:80].ljust(80) for _, vals in fields) for i in range(n))
    base.with_suffix(".dbf").write_bytes(hdr + fd + b"\r" + rows + b"\x1a")
    base.with_suffix(".cpg").write_text("UTF-8")


def rect(b):
    return [[(b[0], b[2]), (b[0], b[3]), (b[1], b[3]), (b[1], b[2]), (b[0], b[2])]]


def cordon_segment():
    g = s38.rd("Drivers/geology_units.tif")
    o = g == 12
    cols = np.where(o.any(0))[0]
    xs = np.array([s38.PX[0, c] for c in cols])
    ys = np.array([s38.PY[o[:, c].nonzero()[0].max(), c] for c in cols])
    keep = np.abs(ys - np.median(ys)) < 1000
    for _ in range(3):
        k, b = np.polyfit(xs[keep], ys[keep], 1)
        keep = np.abs(ys - (k * xs + b)) < 100
    x0, x1 = xs[keep].min() - 15, xs[keep].max() + 15
    return [(x0, k * x0 + b), (x1, k * x1 + b)]


def truecolor(year):
    ch = []
    for nm in ("SR_B3", "SR_B2", "SR_B1"):
        x = s38.band(year, nm)
        lo, hi = np.percentile(x[AOI], 2), np.percentile(x[AOI], 98)
        ch.append(np.clip((x - lo) / (hi - lo) * 254 + 1, 1, 255))
    rgb = np.dstack(ch).astype("uint8")
    rgb[~AOI] = 0
    return rgb


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    massif, hills = s38.terrain_mask()
    M = massif | hills
    U = {y: (s38.rd(f) == 1) & AOI & ~M & D for y, f in (
        (2003, "Final_Products/Safaga_Urban_2003_Final.tif"), (2014, "Final_Products/Safaga_Urban_2014_Final.tif"),
        (2025, "Final_Products/Safaga_Urban_2025_Observed.tif"))}
    g1 = (s38.rd("Revision_TerrainRule/Safaga_Growth_2003_2014_terrain.tif") == 1) & D
    g2 = (s38.rd("Revision_TerrainRule/Safaga_Growth_2014_2025_terrain.tif") == 1) & D
    BLUE, ORANGE, DARK, GREY = "#86b6ef", "#eb6834", "#8b1a1a", "#c9c9c9"

    # backgrounds
    for y in ("2003", "2014", "2025"):
        write(f"00_Background/TrueColor_{y}_RGB.tif", truecolor(y), 0)
    # vectors
    shapefile("00_Vectors/Cordon_boundary_from_Fig2-2", 3, [[cordon_segment()]],
              [("name", ["Cordon boundary (traced from thesis Fig. 2-2, +/-150 m)"])])
    shapefile("00_Vectors/City_zone_frame", 5, [rect(CITY)], [("name", ["City zone frame (enlarged panels)"])])
    shapefile("00_Vectors/West_junction_area", 5, [rect(s38.JUNCTION)], [("name", ["West junction area"])])
    shapefile("00_Vectors/Zone_limits", 3, [[[(587000.0, 2956000.0), (596000.0, 2956000.0)]],
                                             [[(587000.0, 2962000.0), (596000.0, 2962000.0)]]],
              [("name", ["South / City limit (2,956 km N)", "City / North limit (2,962 km N)"])])

    # Fig 5-3 urban maps, Fig 5-4 growth maps
    for y in (2003, 2014, 2025):
        write(f"Fig_5-3_Urban_maps/Urban_{y}_civilian.tif", u8(U[y]), 255, {0: "#ffffff", 1: BLUE})
    write("Fig_5-4_Growth_maps/Growth_2003_2014.tif", u8(np.where(g1, 2, np.where(U[2003], 1, 0))), 255,
          {0: "#ffffff", 1: GREY, 2: ORANGE})
    write("Fig_5-4_Growth_maps/Growth_2014_2025.tif", u8(np.where(g2, 2, np.where(U[2014], 1, 0))), 255,
          {0: "#ffffff", 1: GREY, 2: ORANGE})

    # Fig 5-5 terrain and geology
    elev = s38.band("2003", "Elevation")
    write("Fig_5-5_Terrain_geology/Elevation_SRTM_m.tif", f32(elev, AOI & (elev > -1000)), -9999.0)
    write("Fig_5-5_Terrain_geology/TPI_330m.tif", f32(np.load(TD / "drv_tpi.npy")), -9999.0)
    write("Fig_5-5_Terrain_geology/Distance_to_wadi_zone_m.tif", f32(np.load(TD / "drv_dist_wadi.npy")), -9999.0)
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    wadi = AOI & (con != 255) & ((con & 4) > 0)
    write("Fig_5-5_Terrain_geology/Wadi_flood_zone_MERIT.tif", u8(wadi), 255, {0: "#ffffff", 1: "#1f78b4"})
    g = s38.rd("Drivers/geology_units.tif").astype(int)
    grp = np.zeros(g.shape, "uint8")
    for k, units in enumerate(([1], [2], [3, 4, 5], [6, 7, 8, 9, 10, 11], [12]), 1):
        grp[np.isin(g, units)] = k
    write("Fig_5-5_Terrain_geology/Geology_groups.tif", u8(grp), 255,
          {1: "#fff2ae", 2: "#e0c27a", 3: "#c9b400", 4: "#0b7783", 5: "#c8c8c8"})
    write("Fig_5-5_Terrain_geology/Geology_units_11.tif", u8(g.astype("uint8")), 255)

    # Fig 5-7 probability + prediction 2025
    p = MP["prob14"].astype("float64")
    write("Fig_5-7_Probability_prediction/Growth_probability_2014_state.tif", f32(p, AOI & (p > -1)), -9999.0)
    U14 = MP["U14"] & D
    pred = MP["u_pred"] & D & ~U14
    write("Fig_5-7_Probability_prediction/Predicted_2025.tif", u8(np.where(pred, 2, np.where(U14, 1, 0))), 255,
          {0: "#ffffff", 1: BLUE, 2: ORANGE})
    # Fig 5-8 validation
    obs = MP["obs2"] & D
    F25 = (s38.rd("Final_Products/Safaga_Urban_2025_Observed.tif") == 1) & AOI
    dom2 = D & ~s38.water("2014") & ~MP["U14"] & ~(s38.roads(F25) & AOI & ~M)   # Step 32 evaluation domain
    sim = MP["u_pred"] & ~MP["U14"] & dom2
    val = np.where(obs & sim, 2, np.where(obs & ~sim, 3, np.where(sim & ~obs, 4, np.where(U14, 1, 0))))
    write("Fig_5-8_Validation_2025/Validation_classes_2025.tif", u8(val), 255,
          {0: "#ffffff", 1: GREY, 2: "#2a9d4b", 3: "#d7301f", 4: "#f2b134"})
    # Fig 5-10 / 5-11 scenarios
    U25 = MP["U25"] & D
    zone = AOI & (wadi | (s38.rd("Drivers/drv2003_dist_coast.tif").astype("float64") <= 200.0))
    write("Fig_5-10_5-11_Scenarios/Constraint_zone_wadi_plus_200m_setback.tif", u8(zone), 255,
          {0: "#ffffff", 1: "#afe3d0"})
    for sc in ("BAU", "Compact", "Planned"):
        n35 = MP[f"u35_{sc}"] & D & ~U25
        n45 = MP[f"u45_{sc}"] & D & ~MP[f"u35_{sc}"]
        write(f"Fig_5-10_5-11_Scenarios/Scenario_{sc}_2035.tif", u8(np.where(n35, 2, np.where(U25, 1, 0))), 255,
              {0: "#ffffff", 1: BLUE, 2: ORANGE})
        write(f"Fig_5-10_5-11_Scenarios/Scenario_{sc}_2045.tif",
              u8(np.where(n45, 3, np.where(n35, 2, np.where(U25, 1, 0)))), 255,
              {0: "#ffffff", 1: BLUE, 2: ORANGE, 3: DARK})

    # chart data
    cd = OUT / "Charts_data"
    cd.mkdir()
    with open(cd / "Fig_5-6_driver_importance.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "period", "driver", "importance_mean", "importance_sd"])
        for m in ("M0", ADOPTED):
            for k, per in (("rf1", "2003-2014"), ("rf2", "2014-2025")):
                for drv, (a, b) in N[m][k]["importance"].items():
                    w.writerow([m, per, drv, round(a, 5), round(b, 5)])
    with open(cd / "Fig_5-9_model_performance.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "FoM_calibration", "FoM_validation_2025", "FoM_no_junction", "FoM_P_RF_only",
                    "agreement_30m", "agreement_90m", "agreement_150m", "null_agreement"])
        for m in ("M0", "M1", "M2"):
            n = N[m]
            w.writerow([m, n["ca1"][4], round(n["validation"]["full|RF-CA"]["FoM"], 4),
                        round(n["validation"]["no_junction|RF-CA"]["FoM"], 4),
                        round(n["validation"]["full|P_RF only"]["FoM"], 4)] +
                       [round(100 * n["multires"][f"full|RF-CA|{r}"], 2) for r in (30, 90, 150)] +
                       [round(100 * n["multires"]["full|no change|30"], 2)])
    net = json.loads((TD / "65_net_demand_sensitivity.json").read_text())
    with open(cd / "Fig_5-12_civilian_area_2003_2045.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["year", "type", "civilian_km2_gross_demand", "civilian_km2_net_demand"])
        for y, v in ((2003, 10.22), (2014, 11.60), (2025, round(N[ADOPTED]["civil25"] * 0.0009, 2))):
            w.writerow([y, "observed", v, v])
        for y, k in ((2035, "ind35"), (2045, "ind45")):
            w.writerow([y, "projected (BAU)", round(N[ADOPTED][k]["BAU"]["civil_px"] * 0.0009, 2),
                        round(net[k]["BAU"]["civil_px"] * 0.0009, 2)])

    # figures renamed to the chapter numbering
    fg = OUT / "Figures_as_in_chapter"
    fg.mkdir()
    TF = ROOT / "Thesis_Figures_Colab"
    for src, dst in (("Fig_5-1.png", "Fig_5-01_flowchart.png"), ("Fig_5-4b_terrain_drivers.png", "Fig_5-05_terrain_geology.png"),
                     ("Fig_5-x_importance.png", "Fig_5-06_driver_importance.png"), ("Fig_5-5.png", "Fig_5-07_probability_prediction_2025.png"),
                     ("Fig_5-6.png", "Fig_5-08_validation_2025.png"), ("Fig_5-7.png", "Fig_5-09_model_performance.png"),
                     ("Fig_5-8.png", "Fig_5-10_scenarios_2035.png"), ("Fig_5-9.png", "Fig_5-11_scenarios_2035_2045.png"),
                     ("Fig_5-10_area_2003_2045.png", "Fig_5-12_civilian_area_2003_2045.png")):
        shutil.copy(TF / src, fg / dst)
    shutil.copy(TD / "README_ArcGIS_template.md", OUT / "README_ArcGIS.md")
    old = ROOT / "Thesis" / "ch5_original_media"          # figures 5-2 to 5-4 of the chapter (unchanged maps)
    for src, dst in (("image3.jpeg", "Fig_5-02_composites.jpeg"), ("image4.png", "Fig_5-03_urban_maps.png"),
                     ("image5.png", "Fig_5-04_growth_maps.png")):
        if (old / src).exists():
            shutil.copy(old / src, fg / dst)
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f.relative_to(OUT))


if __name__ == "__main__":
    main()
