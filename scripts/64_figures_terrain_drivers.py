"""
Step 64 - Chapter 5 figures for the terrain-driver chain (Step 63) and the 2035 / 2045 scenarios.

Reads Revision_TerrainDrivers/63_numbers_<M>.json and 63_maps_<M>.npz (adopted model from 63_adopted.txt).
Writes Thesis_Figures_Colab/Fig_5-*.png (300 dpi) and GeoTIFFs of the adopted model's maps to
Revision_TerrainDrivers/GeoTIFF/ (ArcGIS Pro ready, master grid).

Run:  python scripts/64_figures_terrain_drivers.py
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
import matplotlib.lines
import numpy as np
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch, Polygon, Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s38", ROOT / "scripts" / "38_terrain_rule_revision.py")
s38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s38)
TD = ROOT / "Revision_TerrainDrivers"
FIG = ROOT / "Thesis_Figures_Colab"
FIG.mkdir(exist_ok=True)
AOI = s38.AOI
B = s38.GRID["bounds"]
EXT = (B["xmin"] / 1e3, B["xmax"] / 1e3, B["ymin"] / 1e3, B["ymax"] / 1e3)
DPI, FRAME, NOTE = 300, "#888888", "#52514e"
URBAN, NEW, NEW45, CON_FILL, CON_EDGE = "#86b6ef", "#eb6834", "#8b1a1a", "#afe3d0", "#7bd0b2"
HIT, MISS, FA = "#2a9d4b", "#d7301f", "#f2b134"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.3, "axes.linewidth": 0.8})
ADOPTED = (TD / "63_adopted.txt").read_text().strip()
N = {m: json.loads((TD / f"63_numbers_{m}.json").read_text()) for m in ("M0", "M1", "M2")
     if (TD / f"63_numbers_{m}.json").exists()}
MP = {m: {k: (v & s38.CIVIL if v.dtype == bool else v) for k, v in np.load(TD / f"63_maps_{m}.npz").items()}
      for m in N}          # display: civilian domain only (restricted area never shown)
LABEL = {"dist_urban": "Distance to urban", "dist_roads": "Distance to roads", "dist_coast": "Distance to coast",
         "slope": "Slope", "dist_port": "Distance to port", "elevation": "Elevation", "tpi": "TPI (330 m)",
         "dist_wadi": "Distance to wadi zone", "geo_G1_coastal": "Geology G1 coastal", "geo_G2_wadi": "Geology G2 wadi deposits", "geo_G3_sedimentary": "Geology G3 sedimentary", "geo_G4_basement": "Geology G4 basement"}


def truecolor(alpha=0.55):
    ch = []
    for nm in ("SR_B3", "SR_B2", "SR_B1"):
        x = s38.band("2025", nm)
        lo, hi = np.percentile(x[AOI], 2), np.percentile(x[AOI], 98)
        ch.append(np.clip((x - lo) / (hi - lo), 0, 1))
    ch.append(np.where(AOI, alpha, 0.0))
    return np.dstack(ch)


def ov(layers):
    o = np.zeros(AOI.shape + (4,))
    for m, c, a in layers:
        o[m] = to_rgba(c, a)
    return o


CITY = (588.0, 595.3, 2956.0, 2962.4)      # city zone frame, as in the earlier Fig09 (scripts/50)


def cordon_line(ax):
    """Northern cordon boundary traced from thesis Figure 2-2 (edge of the 'outside' code 12 of Step 63a)."""
    g = s38.rd("Drivers/geology_units.tif")
    o = g == 12
    cols = np.where(o.any(0))[0]
    xs = [s38.PX[0, c] / 1e3 for c in cols]
    ys = np.array([s38.PY[o[:, c].nonzero()[0].max(), c] / 1e3 for c in cols])
    xs = np.array(xs)
    # the traced boundary is a straight segment on Fig. 2-2: robust line fit (drops the AOI-edge columns)
    keep = np.abs(ys - np.median(ys)) < 1.0
    for _ in range(3):
        k, b = np.polyfit(xs[keep], ys[keep], 1)
        keep = np.abs(ys - (k * xs + b)) < 0.1
    x0, x1 = xs[keep].min(), xs[keep].max()
    ax.plot([x0, x1], [k * x0 + b, k * x1 + b], color="#5b2a86", lw=1.0, ls=(0, (4, 2)), zorder=6)


def city_box(ax):
    ax.add_patch(Rectangle((CITY[0], CITY[2]), CITY[1] - CITY[0], CITY[3] - CITY[2], fill=False,
                           edgecolor="black", lw=0.8, zorder=7))


def frame_city(ax, title, left=True):
    ax.set_xlim(CITY[0], CITY[1]), ax.set_ylim(CITY[2], CITY[3])
    for sp in ax.spines.values():
        sp.set_color(FRAME)
    ax.set_xticks([589, 591, 593, 595])
    ax.set_yticks([2957, 2959, 2961])
    ax.tick_params(labelsize=5.5)
    if not left:
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)


def frame(ax, first, title):
    ax.set_xlim(EXT[0], EXT[1]), ax.set_ylim(EXT[2], EXT[3])
    for sp in ax.spines.values():
        sp.set_color(FRAME)
    ax.set_xticks([588, 590, 592, 594])
    ax.set_yticks([2952.5, 2955.0, 2957.5, 2960.0, 2962.5, 2965.0, 2967.5])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.tick_params(labelsize=6)
    if not first:
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=8, fontweight="bold", pad=4)
    if first:
        x0, y, h = 587.85, 2951.62, 0.11
        ax.add_patch(Rectangle((x0, y), 1.0, h, facecolor="black", edgecolor="black", lw=0.5, zorder=5))
        ax.add_patch(Rectangle((x0 + 1.0, y), 1.0, h, facecolor="white", edgecolor="black", lw=0.5, zorder=5))
        ax.text(x0, y + h + 0.12, "0", ha="center", va="bottom", fontsize=6)
        ax.text(x0 + 2.0, y + h + 0.12, "2 km", ha="center", va="bottom", fontsize=6)


def north(fig, x=0.035, y=0.885):
    fig.add_artist(Polygon([(x, y + 0.045), (x - 0.012, y), (x, y + 0.01)], closed=True, transform=fig.transFigure,
                           facecolor="white", edgecolor="black", lw=0.8))
    fig.add_artist(Polygon([(x, y + 0.045), (x + 0.012, y), (x, y + 0.01)], closed=True, transform=fig.transFigure,
                           facecolor="#222222", edgecolor="#222222", lw=0.8))
    fig.text(x, y - 0.018, "N", ha="center", fontsize=7.5, fontweight="bold")


def three_panels(h_in=4.4):
    fig = plt.figure(figsize=(5.45, h_in), dpi=DPI)
    axs = [fig.add_axes([0.085 + i * 0.315, 0.16, 0.265, 0.77]) for i in range(3)]
    return fig, axs


def con_zone():
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    coast = s38.rd("Drivers/drv2003_dist_coast.tif").astype("float64")
    return AOI & (((con != 255) & ((con & 4) > 0)) | (coast <= 200.0))


def wadi_zone():
    con = s38.rd("Model/Safaga_Constraints_Planned_2035.tif")
    return AOI & (con != 255) & ((con & 4) > 0)


def fig_terrain():
    elev = s38.band("2003", "Elevation")
    elev = np.where(AOI & (elev > -1000), elev, np.nan)
    tpi = np.where(AOI, np.load(TD / "drv_tpi.npy").astype("float64"), np.nan)
    dw = np.where(AOI, np.load(TD / "drv_dist_wadi.npy").astype("float64"), np.nan)
    g = s38.rd("Drivers/geology_units.tif").astype(int)
    grp = np.full(AOI.shape, np.nan)
    for k, units in enumerate(([1], [2], [3, 4, 5], [6, 7, 8, 9, 10, 11]), 1):
        grp[np.isin(g, units) & AOI] = k
    grp[(g == 12) & AOI] = 5
    fig = plt.figure(figsize=(7.0, 4.5), dpi=DPI)
    axs = [fig.add_axes([0.065 + i * 0.235, 0.17, 0.2, 0.76]) for i in range(4)]
    xs = np.linspace(EXT[0], EXT[1], AOI.shape[1])
    ys = np.linspace(EXT[3], EXT[2], AOI.shape[0])
    im = axs[0].imshow(elev, extent=EXT, cmap="terrain", vmin=-20, vmax=440, interpolation="nearest")
    cs = axs[0].contour(xs, ys, np.nan_to_num(elev, nan=-50), levels=np.arange(50, 450, 50), colors="#3b2f2f",
                        linewidths=0.35)
    axs[0].clabel(cs, levels=[100, 200, 300], fontsize=4.5, fmt="%d")
    im2 = axs[1].imshow(tpi, extent=EXT, cmap="RdBu_r", vmin=-15, vmax=15, interpolation="nearest")
    im3 = axs[2].imshow(dw, extent=EXT, cmap="YlGnBu_r", vmin=0, vmax=600, interpolation="nearest")
    axs[2].imshow(ov([(wadi_zone(), "#1f78b4", 0.55)]), extent=EXT, interpolation="nearest")
    gcol = ["#fff2ae", "#e0c27a", "#c9b400", "#0b7783", "#c8c8c8"]
    axs[3].imshow(grp, extent=EXT, cmap=ListedColormap(gcol), vmin=0.5, vmax=5.5, interpolation="nearest")
    for i, (ax, t) in enumerate(zip(axs, ("(a) Elevation (m)", "(b) TPI (m)", "(c) Dist. to wadi (m)",
                                          "(d) Geology"))):
        frame(ax, i == 0, t)
    axs[3].set_xticklabels([])
    for ax, img in ((axs[0], im), (axs[1], im2), (axs[2], im3)):
        cax = fig.add_axes([ax.get_position().x0, 0.10, ax.get_position().width, 0.016])
        cb = fig.colorbar(img, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=4.8)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(gcol, (
        "G1 Quaternary coastal / sabkha", "G2 Wadi deposits", "G3 Cretaceous–Tertiary sediments",
        "G4 Precambrian basement", "Outside Fig. 2-2 (nearest unit used)"))],
        loc="center left", bbox_to_anchor=(0.765, 0.055), frameon=False, fontsize=4.4, handlelength=1.2)
    north(fig, 0.03)
    fig.text(0.4, 0.025, "SRTM GL1 30 m, contours every 50 m; TPI = elevation minus 330 m window mean; wadi zone (blue) = "
             "MERIT Hydro upstream area ≥ 1 km² or HAND ≤ 5 m;\ngeology = rock units of Figure 2-2 (Chapter 2) grouped "
             "and resampled to 30 m. UTM 36N (km).", ha="center", fontsize=4.6, color=NOTE)
    fig.savefig(FIG / "Fig_5-4b_terrain_drivers.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def fig_probability():
    m = MP[ADOPTED]
    p = np.where(AOI & (m["prob14"] > -1), m["prob14"], np.nan)
    U14 = m["U14"]
    newp = m["u_pred"] & ~U14
    bg = truecolor()
    fig = plt.figure(figsize=(6.3, 4.6), dpi=DPI)
    a0 = fig.add_axes([0.07, 0.17, 0.25, 0.76])
    a1 = fig.add_axes([0.37, 0.17, 0.25, 0.76])
    a2 = fig.add_axes([0.665, 0.37, 0.32, 0.36])
    im = a0.imshow(p, extent=EXT, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    for ax in (a1, a2):
        ax.imshow(bg, extent=EXT, interpolation="nearest")
        ax.imshow(ov([(U14, URBAN, 1.0), (newp, NEW, 1.0)]), extent=EXT, interpolation="nearest")
    frame(a0, True, "(a) Growth probability")
    frame(a1, False, "(b) Predicted urban 2025")
    frame_city(a2, "(c) City zone (enlarged)")
    for ax in (a0, a1):
        city_box(ax)
    cax = fig.add_axes([0.07, 0.085, 0.25, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5)
    cb.set_label("P_RF (2014 state; rank use only)", fontsize=5.5)
    fig.legend(handles=[Patch(color=URBAN, label="Urban 2014"), Patch(color=NEW, label="Predicted growth 2014–2025"),
                        Patch(facecolor="none", edgecolor="black", label="City zone frame")],
               loc="center", bbox_to_anchor=(0.80, 0.2), ncol=1, frameon=False, fontsize=5.6)
    north(fig, 0.035)
    fig.savefig(FIG / "Fig_5-5.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def fig_validation():
    m = MP[ADOPTED]
    U14, obs, sim = m["U14"], m["obs2"], m["u_pred"] & ~m["U14"]
    h, mi, fa = obs & sim, obs & ~sim, sim & ~obs
    bg = truecolor()
    lay = ov([(U14, "#c9c9c9", 1.0), (h, HIT, 1.0), (mi, MISS, 1.0), (fa, FA, 1.0)])
    fig = plt.figure(figsize=(5.6, 4.6), dpi=DPI)
    a0 = fig.add_axes([0.08, 0.17, 0.30, 0.76])
    a1 = fig.add_axes([0.46, 0.33, 0.52, 0.48])
    for ax in (a0, a1):
        ax.imshow(bg, extent=EXT, interpolation="nearest")
        ax.imshow(lay, extent=EXT, interpolation="nearest")
    j = s38.JUNCTION
    for ax in (a0, a1):
        ax.add_patch(Rectangle((j[0] / 1e3, j[2] / 1e3), (j[1] - j[0]) / 1e3, (j[3] - j[2]) / 1e3, fill=False,
                               edgecolor="black", lw=0.7, ls="--"))
    frame(a0, True, "(a) Whole study area")
    frame_city(a1, "(b) City zone (enlarged)")
    city_box(a0)
    v = N[ADOPTED]["validation"]["full|RF-CA"]
    fig.legend(handles=[Patch(color="#c9c9c9", label="Urban 2014"), Patch(color=HIT, label=f"Hits ({v['hits']:,})"),
                        Patch(color=MISS, label=f"Misses ({v['misses']:,})"),
                        Patch(color=FA, label=f"False alarms ({v['false_alarms']:,})"),
                        Patch(facecolor="none", edgecolor="black", ls="--", label="West junction area")],
               loc="center", bbox_to_anchor=(0.5, 0.06), ncol=3, frameon=False, fontsize=5.6)
    north(fig, 0.04)
    fig.savefig(FIG / "Fig_5-6.png", dpi=DPI, facecolor="white")
    plt.close(fig)


def fig_performance():
    models = [m for m in ("M0", "M1", "M2") if m in N]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 2.5), dpi=DPI, gridspec_kw={"wspace": 0.32})
    groups = [("Calibration\n2003–2014", lambda n: n["ca1"][4]), ("Validation\n2025", lambda n: n["validation"]["full|RF-CA"]["FoM"]),
              ("Validation 2025\n(no junction)", lambda n: n["validation"]["no_junction|RF-CA"]["FoM"]),
              ("P_RF only\n2025", lambda n: n["validation"]["full|P_RF only"]["FoM"])]
    cols = {"M0": "#9aa5b1", "M1": "#2f6db5", "M2": "#7b3294"}
    w = 0.8 / len(models)
    for i, mdl in enumerate(models):
        vals = [f(N[mdl]) for _, f in groups]
        x = np.arange(len(groups)) + (i - (len(models) - 1) / 2) * w
        a.bar(x, vals, w, color=cols[mdl], label={"M0": "M0 (5 drivers)", "M1": "M1 (+ terrain)",
                                                   "M2": "M2 (+ terrain + geology)"}[mdl])
        for xx, vv in zip(x, vals):
            a.text(xx, vv + 0.004, f"{vv:.3f}", ha="center", fontsize=4.3, rotation=90)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([g for g, _ in groups], fontsize=4.6)
    a.set_ylabel("Figure of Merit")
    a.set_ylim(0, 0.36)
    a.legend(fontsize=5, frameon=False, loc="upper left")
    a.set_title("(a) FoM", fontsize=7.5, fontweight="bold")
    res = [30, 90, 150]
    for mdl in models:
        b.plot(res, [100 * N[mdl]["multires"][f"full|RF-CA|{r}"] for r in res], "o-", color=cols[mdl], ms=3, lw=1,
               label=f"RF–CA {mdl}")
    b.plot(res, [100 * N[models[0]]["multires"][f"full|no change|{r}"] for r in res], "s--", color="black", ms=2.5,
           lw=0.8, label="No change (null)")
    b.set_xticks(res)
    b.set_xlabel("Resolution (m)")
    b.set_ylabel("Agreement (%)")
    b.legend(fontsize=5, frameon=False)
    b.set_title("(b) Multi-resolution agreement 2025", fontsize=7.5, fontweight="bold")
    for ax in (a, b):
        ax.tick_params(labelsize=5.5)
    fig.savefig(FIG / "Fig_5-7.png", dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_importance():
    models = [m for m in ("M0", ADOPTED) if m in N]
    models = list(dict.fromkeys(models))
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.6), dpi=DPI, sharey=True, gridspec_kw={"wspace": 0.08})
    names = N[models[-1]]["drivers"]
    cols = {"M0": "#9aa5b1", "M1": "#2f6db5", "M2": "#7b3294"}
    for ax, k, t in zip(axs, ("rf1", "rf2"), ("(a) Calibration 2003–2014", "(b) Recalibration 2014–2025")):
        h = 0.8 / len(models)
        for i, mdl in enumerate(models):
            imp = N[mdl][k]["importance"]
            y = np.arange(len(names)) + (i - (len(models) - 1) / 2) * h
            ax.barh(y, [imp[n][0] if n in imp else 0 for n in names], h,
                    xerr=[imp[n][1] if n in imp else 0 for n in names], color=cols[mdl], error_kw={"lw": 0.5},
                    label=mdl)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([LABEL.get(n, n) for n in names], fontsize=5.5)
        ax.invert_yaxis()
        ax.set_title(t, fontsize=7, fontweight="bold")
        ax.set_xlabel("Permutation importance (AUC decrease)", fontsize=5.5)
        ax.tick_params(labelsize=5.5)
    axs[0].legend(fontsize=5.5, frameon=False, loc="center right")
    fig.savefig(FIG / "Fig_5-x_importance.png", dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_scenarios(year):
    m = MP[ADOPTED]
    U25 = m["U25"]
    bg = truecolor()
    zone = con_zone()
    fig = plt.figure(figsize=(5.6, 7.6), dpi=DPI)
    top = [fig.add_axes([0.085 + i * 0.31, 0.42, 0.265, 0.55]) for i in range(3)]
    bot = [fig.add_axes([0.075 + i * 0.31, 0.155, 0.285, 0.225]) for i in range(3)]
    for i, (sc, t) in enumerate(zip(("BAU", "Compact", "Planned"), ("(a) Business as usual", "(b) Compact",
                                                                     "(c) Planned"))):
        n35 = m[f"u35_{sc}"] & ~U25
        layers = [(U25, URBAN, 1.0), (n35, NEW, 1.0)]
        if year == 2045:
            layers.append((m[f"u45_{sc}"] & ~m[f"u35_{sc}"], NEW45, 1.0))
        lay = ov(layers)
        for ax in (top[i], bot[i]):
            ax.imshow(bg, extent=EXT, interpolation="nearest")
            ax.imshow(ov([(zone, CON_FILL, 0.85)]), extent=EXT, interpolation="nearest")
            ax.imshow(lay, extent=EXT, interpolation="nearest")
        frame(top[i], i == 0, t)
        city_box(top[i])
        frame_city(bot[i], t.split(") ")[0] + "′) City zone", left=(i == 0))
    h = [Patch(color=URBAN, label="Urban 2025"), Patch(color=NEW, label="New urban 2025–2035")]
    if year == 2045:
        h.append(Patch(color=NEW45, label="New urban 2035–2045"))
    h += [Patch(facecolor=CON_FILL, edgecolor=CON_EDGE, label="Wadi/flood zone + 200 m coastal setback"),
          Patch(facecolor="none", edgecolor="black", label="City zone (enlarged below)")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5, 0.075), ncol=2, frameon=False, fontsize=5.8)
    fig.text(0.5, 0.012, f"Model {ADOPTED} (RF–CA with terrain and geology drivers); demand 6,480 cells per 10-year step in "
             "all scenarios" + ("; 2035–2045 is a chained, indicative step." if year == 2045 else ".") +
             "\nStatistics cover the whole study area; the lower row enlarges the city zone. UTM 36N (km).",
             ha="center", fontsize=4.8, color=NOTE)
    north(fig, 0.035, 0.935)
    fig.savefig(FIG / ("Fig_5-8.png" if year == 2035 else "Fig_5-9.png"), dpi=DPI, facecolor="white")
    plt.close(fig)


def fig_growth_curve():
    """Civilian urban area 2003-2045 (observed and projected)."""
    n = N[ADOPTED]
    obs = {2003: 10.22, 2014: 11.60, 2025: n["civil25"] * 0.0009}
    proj = {2035: n["ind35"]["BAU"]["civil_px"] * 0.0009, 2045: n["ind45"]["BAU"]["civil_px"] * 0.0009}
    fig, ax = plt.subplots(figsize=(4.0, 2.3), dpi=DPI)
    ax.plot(list(obs), list(obs.values()), "o-", color="#2f6db5", lw=1.2, ms=3.5, label="Observed (Landsat, terrain rule)")
    ax.plot([2025] + list(proj), [obs[2025]] + list(proj.values()), "o--", color="#eb6834", lw=1.2, ms=3.5,
            label="Projected (RF–CA, linear demand)")
    for x, y in {**obs, **proj}.items():
        ax.text(x, y + 0.6, f"{y:.2f}", ha="center", fontsize=5.5)
    ax.set_xticks([2003, 2014, 2025, 2035, 2045])
    ax.set_ylabel("Civilian urban area (km²)", fontsize=6)
    ax.set_ylim(0, 31)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    ax.tick_params(labelsize=6)
    fig.savefig(FIG / "Fig_5-10_area_2003_2045.png", dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def geotiffs():
    out = TD / "GeoTIFF"
    out.mkdir(exist_ok=True)
    m = MP[ADOPTED]

    def bm(a):
        return np.where(AOI, a.astype("uint8"), 255)
    layers = {f"Safaga_Predicted_2025_{ADOPTED}.tif": m["u_pred"]}
    for sc in ("BAU", "Compact", "Planned"):
        layers[f"Safaga_Urban_2035_{sc}_{ADOPTED}.tif"] = m[f"u35_{sc}"]
        layers[f"Safaga_Urban_2045_{sc}_{ADOPTED}.tif"] = m[f"u45_{sc}"]
    for fn, a in layers.items():
        s38.write_u8(out / fn, bm(a & AOI), f"{fn} (Step 63, model {ADOPTED})", True)


if __name__ == "__main__":
    fig_terrain()
    fig_probability()
    fig_validation()
    fig_performance()
    fig_importance()
    fig_scenarios(2035)
    fig_scenarios(2045)
    fig_growth_curve()
    geotiffs()
    print("figures ->", FIG)
