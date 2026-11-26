"""
Step 40b - Desert-road rule: wide road layer (5x5, elongated shapes only), mass protecting sparse fabric, sensitivity.

Safaga Urban Growth Modeling (MSc thesis). Review stage - nothing downstream is re-run, no original file is touched.

  Base U_t = civilian urban after the terrain + ring-road mask (Revision_RingRoad/*_civilian_ring.tif).
  Road layers (author's decision (b), 2026-10-19), both minus the terrain + ring-road mask:
    V3 = Drivers/Safaga_roads_<t>.tif (approved Step 24 rule: 3x3 opening, diagonal >= 300 m, urban share <= 30% in 7x7)
    V5 = V3 OR elongated wide-road components (see wide_roads): urban pixels of the frozen map removed by a 5x5 opening (features
         < 150 m wide), 8-connected components with bounding-box diagonal L >= 600 m (twice the Step 24 length) AND
         L / W >= 10, where W = component area / L is the mean width (long, thin shapes only - protects narrow
         coastal built-up strips).
  Built-up mass (one rule for all years):
    old = U eroded 2 px, dilated 5 px (3x3 square, iterated)                                   (Step 40)
    new = old OR (share of non-road urban, U minus the road layer, in the 11 x 11 window (330 m) >= 0.30)
          -> streets inside sparse built fabric are protected; 0.30 = the urban-share limit of the approved road rule.
  Removed_t = U_t AND distance to the road layer <= 45 m AND NOT mass_t.

Outputs (Revision_DesertRoads/): 40b_sensitivity_areas_growth.csv, 40b_returned_by_new_mass.csv,
  40b_mass_before_after.png, 40b_north_coast_clip_2025.png, 40b_north_coast_points.csv / .kml,
  Safaga_DesertRoadRemoved_V5.tif (bit 1 = 2003, 2 = 2014, 4 = 2025), manual_corrections.csv (empty template)

Run:  C:/Users/DELL/anaconda3/python.exe scripts/40b_desert_roads_sensitivity.py
"""

import csv
import math
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import (binary_dilation, binary_erosion, binary_opening, distance_transform_edt, find_objects, label,
                           uniform_filter)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Revision_DesertRoads"
YEARS = ("2003", "2014", "2025")
FROZEN = {"2003": "2003/Safaga_Urban_2003_Final.tif", "2014": "2014/Safaga_Urban_2014_Final.tif",
          "2025": "2025/Safaga_Urban_2025_Observed.tif"}
SPANS = (("2003", "2014", 11), ("2014", "2025", 11))
ROAD_DIST_M, SHRINK_PX, EXPAND_PX, PIXEL = 45.0, 2, 5, 30
WIDE_MIN_LEN_M, WIDE_MIN_ELONG, DENS_WIN, DENS_MIN = 600.0, 10.0, 11, 0.30
COAST_BOX = (592.8, 593.7, 2961.8, 2963.4)          # km (x0, x1, y0, y1), review clip
SPARSE_BOX = (591.5, 592.8, 2957.7, 2959.6)
S3 = np.ones((3, 3), bool)


def rd(rel):
    with rasterio.open(ROOT / rel) as src:
        return src.read(1), src.profile, src.bounds


def wide_roads(U):
    """Elongated wide-road components (revised before reporting: the bounding-box diagonal / mean-width test of the first
    draft also captured coastal built-up strips and street networks, and missed dashed road lines).
    Narrow pixels (removed by a 5x5 opening) are grouped across 1-pixel gaps; per component, PCA of the pixel
    coordinates gives length L = sqrt(12 l1) and width W = sqrt(12 l2) (exact for a straight band). Kept if L >= 600 m,
    L / W >= 10 (long and straight) and the mean share of OTHER urban in the 11 x 11 window around its pixels <= 0.30
    (it crosses open land, the logic of the approved road rule)."""
    narrow = U & ~binary_opening(U, structure=np.ones((5, 5), bool))
    lab, _ = label(binary_dilation(narrow, S3), structure=S3)
    lab = np.where(narrow, lab, 0)
    other = uniform_filter((U & ~narrow).astype("float64"), size=DENS_WIN, mode="constant")
    out = np.zeros(U.shape, bool)
    for i, sl in enumerate(find_objects(lab), 1):
        if sl is None:
            continue
        comp = lab[sl] == i
        if comp.sum() < 3:
            continue
        r, c = np.nonzero(comp)
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([r, c]).astype(float)) + 1 / 12 * np.eye(2)))[::-1]
        L, W = math.sqrt(12 * ev[0]) * PIXEL, math.sqrt(12 * ev[1]) * PIXEL
        if L >= WIDE_MIN_LEN_M and L / W >= WIDE_MIN_ELONG and other[sl][comp].mean() <= DENS_MIN + 1e-9:
            out[sl] |= comp
    return out


def removal(U, R, new_mass):
    mass = binary_dilation(binary_erosion(U, S3, iterations=SHRINK_PX), S3, iterations=EXPAND_PX)
    if new_mass:
        mass |= uniform_filter((U & ~R).astype("float64"), size=DENS_WIN, mode="constant") >= DENS_MIN - 1e-9
    near = distance_transform_edt(~R) * PIXEL <= ROAD_DIST_M + 1e-9
    return U & near & ~mass


def main():
    code, prof, bnd = rd("Revision_RingRoad/Safaga_TerrainRingMask.tif")
    aoi = code != 255
    M = aoi & (code > 0)
    U, R3, R5, rem = {}, {}, {}, {}
    for t in YEARS:
        U[t] = rd(f"Revision_RingRoad/Safaga_Urban_{t}_civilian_ring.tif")[0] == 1
        F = (rd(FROZEN[t])[0] == 1) & aoi
        R3[t] = (rd(f"Drivers/Safaga_roads_{t}.tif")[0] == 1) & aoi & ~M
        R5[t] = (R3[t] | wide_roads(F)) & aoi & ~M
        for v, R in (("V3", R3[t]), ("V5", R5[t])):
            for m in ("old", "new"):
                rem[(t, v, m)] = removal(U[t], R, m == "new")
        print(f"{t}: road layer V3 {int(R3[t].sum()):,} px | V5 {int(R5[t].sum()):,} px (+{int((R5[t] & ~R3[t]).sum()):,})")

    # 1) sensitivity table: areas and growth rates
    variants = [("base (terrain + ring road)", None, None), ("V3, mass old (Step 40)", "V3", "old"),
                ("V3, mass new", "V3", "new"), ("V5, mass new", "V5", "new")]
    rows = []
    for name, v, m in variants:
        area = {t: float(((U[t] & ~rem[(t, v, m)]) if v else U[t]).sum()) * 900 / 1e6 for t in YEARS}
        r = [name] + [round(area[t], 3) for t in YEARS]
        r += [round(float(rem[(t, v, m)].sum()) * 900 / 1e6, 3) if v else 0.0 for t in YEARS]
        for a, b, n in SPANS:
            r += [round((area[b] - area[a]) / n, 3), round(100 * ((area[b] / area[a]) ** (1 / n) - 1), 2)]
        rows.append(r)
    hdr = ["variant", "civ_urban_2003_km2", "civ_urban_2014_km2", "civ_urban_2025_km2", "removed_2003_km2",
           "removed_2014_km2", "removed_2025_km2", "rate_2003_2014_km2_per_yr", "rate_2003_2014_pct_per_yr",
           "rate_2014_2025_km2_per_yr", "rate_2014_2025_pct_per_yr"]
    with open(OUT / "40b_sensitivity_areas_growth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(hdr)
        w.writerows(rows)
    print("\n" + " | ".join(hdr))
    for r in rows:
        print(" | ".join(str(x) for x in r))

    # 3) what the new mass returns, and whether road-layer pixels came back
    ret_rows = []
    for v, RR in (("V3", R3), ("V5", R5)):
        for t in YEARS:
            back = rem[(t, v, "old")] & ~rem[(t, v, "new")]
            ret_rows.append([v, t, int(back.sum()), int((back & RR[t]).sum()), int((back & ~RR[t]).sum())])
    with open(OUT / "40b_returned_by_new_mass.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["road_layer", "year", "returned_px", "returned_on_road_layer_px", "returned_within_45m_px"])
        w.writerows(ret_rows)
    print("\nreturned by the new mass: road_layer, year, px, on road layer, within 45 m")
    for r in ret_rows:
        print("  " + ", ".join(str(x) for x in r))

    code_v5 = np.zeros(aoi.shape, np.uint8)
    for k, t in enumerate(YEARS):
        code_v5[rem[(t, "V5", "new")]] |= 1 << k
    code_v5[~aoi] = 255
    p = prof.copy()
    p.update(dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(OUT / "Safaga_DesertRoadRemoved_V5.tif", "w", **p) as dst:
        dst.write(code_v5, 1)
        dst.update_tags(NOTE="V5 road layer + new mass; removed pixels bit 1 = 2003, 2 = 2014, 4 = 2025 (Step 40b)")

    # figures
    with rasterio.open(ROOT / "2025/Safaga_feat2025.tif") as src:
        f3 = src.read([3, 2, 1]).astype("float64")
    rgb = np.dstack([np.clip((x - np.percentile(x[aoi], 2)) / (np.percentile(x[aoi], 98) - np.percentile(x[aoi], 2)), 0, 1)
                     for x in f3] + [aoi.astype(float)])
    ext = (bnd.left / 1e3, bnd.right / 1e3, bnd.bottom / 1e3, bnd.top / 1e3)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8})

    def overlay(t, v, m, back=None):
        ov = np.zeros(aoi.shape + (4,))
        ov[U[t] & ~rem[(t, v, m)]] = matplotlib.colors.to_rgba("#2a78d6", 0.7)
        ov[rem[(t, v, m)]] = matplotlib.colors.to_rgba("#e34948", 1.0)
        if back is not None:
            ov[back] = matplotlib.colors.to_rgba("#1baf5a", 1.0)
        return ov

    fig, axes = plt.subplots(2, 3, figsize=(16, 11), dpi=140, facecolor="#fcfcfb")
    for j, t in enumerate(YEARS):
        back = rem[(t, "V5", "old")] & ~rem[(t, "V5", "new")]
        for i, m in enumerate(("old", "new")):
            ax = axes[i, j]
            ax.imshow(rgb, extent=ext, interpolation="nearest")
            ax.imshow(overlay(t, "V5", m, back if m == "new" else None), extent=ext, interpolation="nearest")
            ax.set_xlim(*SPARSE_BOX[:2])
            ax.set_ylim(*SPARSE_BOX[2:])
            ax.tick_params(labelsize=7)
            ax.set_title(f"{t} - mass {'old (Step 40)' if m == 'old' else 'new (+ non-road urban share >= 0.30 in 330 m)'}",
                         loc="left", fontsize=8.5, fontweight="bold")
    fig.legend(handles=[Patch(color="#2a78d6", alpha=0.7, label="urban kept"), Patch(color="#e34948", label="removed"),
                        Patch(color="#1baf5a", label="returned by the new mass")], loc="lower left", ncol=3, frameon=False)
    fig.suptitle("Sparse-fabric area (x 591.5-592.8, y 2957.7-2959.6 km), V5 road layer: old vs new mass. "
                 "Background: 2025 composite", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(OUT / "40b_mass_before_after.png", facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)

    # 2) north-coast clip with lat / long
    x0, x1, y0, y1 = COAST_BOX
    tr = Transformer.from_crs(32636, 4326, always_xy=True)
    rr, cc = np.mgrid[0:aoi.shape[0], 0:aoi.shape[1]]
    px, py = (bnd.left + (cc + 0.5) * PIXEL) / 1e3, (bnd.top - (rr + 0.5) * PIXEL) / 1e3
    box = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
    red = (rem[("2025", "V3", "new")] | rem[("2025", "V5", "new")]) & box
    lab, n = label(red, structure=S3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), dpi=150, facecolor="#fcfcfb")
    for ax, v in zip(axes, ("V3", "V5")):
        ax.imshow(rgb, extent=ext, interpolation="nearest")
        ax.imshow(overlay("2025", v, "new"), extent=ext, interpolation="nearest")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(f"2025, road layer {v}, new mass: red = removed", loc="left", fontsize=9, fontweight="bold")
    pts = []
    for i in range(1, n + 1):
        m = lab == i
        cx, cy = px[m].mean() * 1e3, py[m].mean() * 1e3
        lon, lat = tr.transform(cx, cy)
        pts.append([f"P{i}", int(m.sum()), round(cx), round(cy), round(lat, 6), round(lon, 6),
                    "V3 and V5" if (m & rem[("2025", "V3", "new")]).any() else "V5 only"])
        for ax in axes:
            ax.annotate(f"P{i}", (cx / 1e3, cy / 1e3), fontsize=8, fontweight="bold", xytext=(4, 4),
                        textcoords="offset points")
    (lon0, lat0), (lon1, lat1) = (tr.transform(x * 1e3, y * 1e3) for x, y in ((x0, y0), (x1, y1)))
    fig.suptitle(f"North-coast review clip (UTM x {x0}-{x1}, y {y0}-{y1} km; lat {lat0:.5f}-{lat1:.5f} N, "
                 f"lon {lon0:.5f}-{lon1:.5f} E). Background: 2025 composite", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "40b_north_coast_clip_2025.png", facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)
    with open(OUT / "40b_north_coast_points.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["point", "pixels", "utm_x", "utm_y", "lat", "lon", "removed_by"])
        w.writerows(pts)
    marks = "".join(f"<Placemark><name>{q[0]} ({q[1]} px, {q[6]})</name><Point><coordinates>{q[5]},{q[4]},0"
                    f"</coordinates></Point></Placemark>" for q in pts)
    (OUT / "40b_north_coast_points.kml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>Safaga north coast - desert-road rule review 2025</name>{marks}</Document></kml>", encoding="utf-8")
    print(f"\nnorth-coast clip {COAST_BOX}: lat {lat0:.5f}-{lat1:.5f}, lon {lon0:.5f}-{lon1:.5f}; {len(pts)} red clusters")
    for q in pts:
        print("  " + ", ".join(str(x) for x in q))

    mc = OUT / "manual_corrections.csv"
    if not mc.exists():
        mc.write_text("id,year,utm_x_min,utm_x_max,utm_y_min,utm_y_max,lat,lon,action,pixels,reason,decided_by,date\n",
                      encoding="utf-8")


if __name__ == "__main__":
    main()
