"""
Step 63a - Geology driver: the Chapter 2 rock-unit map (Figure 2-2) resampled onto the master grid.

Source: thesis Figure 2-2 (rock units in the Safaga cordon; the author's classification of Sentinel-2 / ASTER / SRTM
based on the Conoco / EGPC 1987 geological map 1:500,000, Quseir sheet). The embedded image (3300 x 2550 px) carries a
geographic graticule: longitude ticks 33 40' ... 34 00' E at x = 288, 708, 1128, 1548, 1968 px and latitude ticks
26 50' ... 26 25' N at y = 182, 602, 1022, 1442, 1862, 2282 px (420 px per 5' on both axes = plate carree, WGS 84).
Each master-grid cell centre (EPSG:32636) is converted to latitude / longitude (UTM inverse, Snyder 1987), located on
the image, and classified to the nearest legend colour (RGB distance <= 40); cells covered by roads, labels or the sea
symbol take the majority unit of their 7 x 7 neighbourhood (iterated). The coastline of the image is checked against
the AOI edge of the master grid (reported).

Output: Drivers/geology_units.tif (uint8; codes below; 12 outside the figure extent (grey hillshade north of the
        cordon); 0 unresolved; 255 outside the AOI),
        Revision_TerrainDrivers/63a_geology_units.csv (area per unit in the AOI), 63a_georef_check.txt
Input:  Revision_TerrainDrivers/source/Fig_2-2_rock_units.png (copy of the thesis image)
"""
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import generic_filter

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
s38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s38)
SRC = ROOT / "Revision_TerrainDrivers" / "source" / "Fig_2-2_rock_units.png"
OUT_TIF = ROOT / "Drivers" / "geology_units.tif"
LON_PX = (288.0, 1968.0, 33 + 40 / 60, 34.0)        # x of 33 40' E and 34 00' E
LAT_PX = (182.0, 2282.0, 26 + 50 / 60, 26 + 25 / 60)
UNITS = [  # code, name (English), name (Arabic, as in the legend of Figure 2-2), legend RGB
    (1, "Quaternary coastal deposits and sabkha", "رواسب العصر الرابع الساحلية والسبخات", (255, 242, 174)),
    (2, "Wadi deposits", "رواسب الأودية", (242, 217, 140)),
    (3, "Oligocene-Pliocene sediments", "صخور الأوليجوسين–البلايوسين الرسوبية", (255, 225, 26)),
    (4, "Paleocene-Eocene sediments", "صخور الباليوسين–الإيوسين الرسوبية", (245, 154, 80)),
    (5, "Upper Cretaceous sediments", "صخور الكريتاسي الأعلى الرسوبية", (154, 205, 50)),
    (6, "Younger granite", "الجرانيت الحديث", (240, 20, 16)),
    (7, "Older granite", "الجرانيت القديم", (242, 118, 94)),
    (8, "Dokhan volcanics", "بركانيات الدخان والفلسيت", (11, 119, 131)),
    (9, "Hammamat sediments", "رواسب الحمامات", (240, 98, 174)),
    (10, "Gabbro and metagabbro", "الجابرو والميتاجابرو", (12, 90, 42)),
    (11, "Metavolcanics and metasediments", "البركانيات والرسوبيات المتحولة", (233, 184, 230)),
]
SEA_RGB = (166, 206, 227)


def utm_inverse(x, y, zone=36):
    """UTM (WGS 84, northern hemisphere) to latitude / longitude in degrees (Snyder 1987, eqs. 8-12 ff.)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x = x - 500000.0
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    c1 = ep2 * np.cos(p1) ** 2
    t1 = np.tan(p1) ** 2
    n1 = a / np.sqrt(1 - e2 * np.sin(p1) ** 2)
    r1 = a * (1 - e2) / (1 - e2 * np.sin(p1) ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = p1 - (n1 * np.tan(p1) / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                         + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6 + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) \
        / np.cos(p1)
    return np.degrees(lat), (zone - 1) * 6 - 180 + 3 + np.degrees(lon)


def main():
    img = np.array(Image.open(SRC).convert("RGB")).astype("float64")
    lat, lon = utm_inverse(s38.PX, s38.PY)
    col = LON_PX[0] + (lon - LON_PX[2]) / (LON_PX[3] - LON_PX[2]) * (LON_PX[1] - LON_PX[0])
    row = LAT_PX[0] + (lat - LAT_PX[2]) / (LAT_PX[3] - LAT_PX[2]) * (LAT_PX[1] - LAT_PX[0])
    # each 30 m cell covers ~1.4 image px: take the median colour of the 3 x 3 image block around the centre
    ci, ri = np.rint(col).astype(int), np.rint(row).astype(int)
    blk = np.stack([img[ri + dy, ci + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    rgb = np.median(blk, 0)
    pal = np.array([u[3] for u in UNITS] + [SEA_RGB], "float64")
    dist = np.sqrt(((rgb[..., None, :] - pal[None, None]) ** 2).sum(-1))
    k = dist.argmin(-1)
    ok = dist.min(-1) <= 40
    code = np.where(ok & (k < len(UNITS)), k + 1, 0).astype("uint8")
    sea = ok & (k == len(UNITS))
    aoi = s38.AOI
    # outside the cordon the figure shows only the grey hillshade: no geology there (code 12, kept as no data)
    # outside = north of the cordon's dashed boundary on Figure 2-2 (traced at x 1300-1700 px: y = 253 - 0.1906 (x - 1300))
    outside = row < (253.0 - 0.1906 * (col - 1300.0)) - 2.0
    code[outside] = 0
    # georeference check: share of AOI cells that fall on the sea symbol, by distance to the AOI edge
    from scipy.ndimage import distance_transform_edt
    d_edge = distance_transform_edt(aoi) * 30.0
    chk = [(lo, hi, float(sea[aoi & (d_edge > lo) & (d_edge <= hi)].mean() * 100)) for lo, hi in
           ((0, 60), (60, 150), (150, 300), (300, 1e9))]

    def mode(v):
        v = v[(v > 0) & (v < 255)]
        return np.bincount(v.astype(int)).argmax() if v.size else 0
    code = np.where(aoi, code, 255).astype("uint8")
    out_ext = aoi & outside
    for _ in range(6):
        hole = aoi & (code == 0) & ~out_ext
        if not hole.any():
            break
        filled = generic_filter(code.astype(float), mode, size=7, mode="constant", cval=255).astype("uint8")
        code[hole] = filled[hole]
    code[out_ext] = 12
    s38.write_u8(OUT_TIF, code, "Geology units from thesis Figure 2-2 (Step 63a)", True)
    out = ROOT / "Revision_TerrainDrivers"
    with open(out / "63a_geology_units.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["code", "unit", "unit_ar", "AOI_px", "AOI_km2", "AOI_pct", "civilian_urban_2025_px"])
        u25 = (s38.rd("Final_Products/Safaga_Urban_2025_Observed.tif") == 1) & s38.CIVIL
        n = int(aoi.sum())
        for c, en, ar, _ in UNITS:
            px = int((code == c).sum())
            w.writerow([c, en, ar, px, round(px * 0.0009, 2), round(100 * px / n, 2), int((u25 & (code == c)).sum())])
        w.writerow([12, "outside the extent of Figure 2-2", "خارج نطاق الشكل (2-2)", int((code == 12).sum()),
                    round(int((code == 12).sum()) * 0.0009, 2), round(100 * int((code == 12).sum()) / n, 2),
                    int((u25 & (code == 12)).sum())])
        w.writerow([0, "unresolved", "غير محدد", int((code == 0).sum()), round(int((code == 0).sum()) * 0.0009, 2),
                    round(100 * int((code == 0).sum()) / n, 2), 0])
    with open(out / "63a_georef_check.txt", "w", encoding="utf-8") as f:
        f.write("Share of AOI cells classified as sea on Figure 2-2, by distance inside the AOI edge (m):\n")
        for lo, hi, p in chk:
            f.write(f"  {lo:>5.0f}-{hi:<7.0f} {p:6.2f} %\n")
    print(open(out / "63a_georef_check.txt").read())
    print(open(out / "63a_geology_units.csv", encoding="utf-8-sig").read())


if __name__ == "__main__":
    main()
