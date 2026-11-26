"""
Step 47 - Figures 6, 8, 9 and 11 redrawn with the north arrow of Figure 4 (kite arrow + N, outside the first panel).

Uses the Step 39 figure code (Revision_RingRoad/figure_code/maps.py) unchanged except the north-arrow function, so the maps, colours,
sizes, legends and numbers are the Step 39 ones (terrain + ring-road rules); the chain is recomputed once (cached in
Revision_Cleanup/figures/chain_cache.pkl; delete it to recompute). Nothing in Revision_RingRoad is written.
Outputs: Revision_Cleanup/figures/Fig06_Growth_Maps_EN_kite.png, Fig08_..._kite.png, Fig09_..._kite.png, Fig11_..._kite.png

Run:  C:/Users/DELL/anaconda3/python.exe scripts/47_figs_north_arrow.py
"""
import sys
from pathlib import Path

from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Revision_RingRoad" / "figure_code"))
OUT = ROOT / "Revision_Cleanup" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

import _chain  # noqa: E402

_chain.OUT_DIR = OUT                       # chain cache goes here, not into Revision_RingRoad
import maps  # noqa: E402


def kite_arrow(ax, *args, cx=65, y_tip=28, height=60, width=37, **kwargs):
    """Kite-shaped north arrow (left half outlined, right half black) outside the first panel, as in Figure 4 / Figure 2."""
    fig = ax.figure
    W, H = (v * fig.dpi for v in fig.get_size_inches())
    xl, xr, xc = cx - width / 2, cx + width / 2, cx
    yb, yn = y_tip + height, y_tip + 0.81 * height
    pt = lambda x, y: (x / W, 1 - y / H)
    kw = dict(transform=fig.transFigure, closed=True, lw=0.9, joinstyle="miter", zorder=10)
    fig.add_artist(Polygon([pt(xc, y_tip), pt(xl, yb), pt(xc, yn)], facecolor="white", edgecolor="black", **kw))
    fig.add_artist(Polygon([pt(xc, y_tip), pt(xr, yb - 0.02 * height), pt(xc, yn)], facecolor="#222222",
                           edgecolor="#222222", **kw))
    fig.text(cx / W, 1 - (yb + 22) / H, "N", ha="center", va="center", fontsize=7.8, fontweight="bold")


maps.north_arrow = kite_arrow

R = _chain.chain_results()
maps.fig6(R, str(OUT / "Fig06_Growth_Maps_EN_kite.png"))
maps.fig8(R, str(OUT / "Fig08_Probability_Prediction_EN_kite.png"))
h, m, f = maps.fig9(R, str(OUT / "Fig09_Validation_Map_EN_kite.png"))
maps.fig11(R, str(OUT / "Fig11_Scenarios_2035_EN_kite.png"), R["demand35"])
print(f"written; validation hits / misses / false alarms = {h} / {m} / {f}")
