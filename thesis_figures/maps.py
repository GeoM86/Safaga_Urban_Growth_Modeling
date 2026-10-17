"""Map figures 4, 6, 8, 9 and 11 of the chapter (v3, terrain rule), in the style of the original thesis figures.
Matplotlib, 300 dpi; the canvas sizes equal those of the chapter images, so they can replace them one to one."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgba
from _chain import AOI, EXTENT, truecolor

DPI = 300
URBAN = '#2a78d6'
URBAN_LIGHT = '#86b6ef'
NEW = '#eb6834'
AMBER = '#eda100'
GREY14 = '#c9c8c3'
HIT, MISS, FA = '#2a78d6', '#eb6834', '#1baf7a'
CON_FILL, CON_EDGE = '#afe3d0', '#7bd0b2'
FRAME = '#888888'
NOTE = '#52514e'
PROB_COLS = ['#cde2fb', '#9ec5f4', '#5598e7', '#256abf', '#0d366b']
BG_ALPHA = 0.55
PROB_ALPHA = 0.85

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.1, 'axes.linewidth': 0.8,
                     'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5})

_BG = {}


def background(year='2025'):
    if year not in _BG:
        tc = truecolor(year)
        tc[..., 3] = np.where(AOI, BG_ALPHA, 0.0)
        _BG[year] = tc
    return _BG[year]


def overlay(layers, shape=AOI.shape):
    ov = np.zeros(shape + (4,))
    for mask, color, alpha in layers:
        ov[mask] = to_rgba(color, alpha)
    return ov


def axes_px(fig, W, H, x0, x1, y0, y1):
    """Axes from pixel box (left, right, top, bottom) on a W x H canvas."""
    return fig.add_axes([x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H])


def style_map_ax(ax, ylabels=True, xlim=None, ylim=None):
    ax.set_xlim(*(xlim or EXTENT[:2]))
    ax.set_ylim(*(ylim or EXTENT[2:]))
    for s in ax.spines.values():
        s.set_color(FRAME)
    ax.set_xticks([588, 590, 592, 594] if xlim is None else ax.get_xticks())
    if ylim is None:
        ax.set_yticks([2952.5, 2955.0, 2957.5, 2960.0, 2962.5, 2965.0, 2967.5])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
    ax.tick_params(labelsize=6.1)
    if not ylabels:
        ax.set_yticklabels([])


def north_arrow(ax, x=0.07, y=0.910):
    ax.annotate('', xy=(x, y + 0.035), xytext=(x, y - 0.012), xycoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.1, mutation_scale=9))
    ax.text(x, y + 0.045, 'N', transform=ax.transAxes, ha='center', va='bottom', fontsize=7.8, fontweight='bold')


def scale_bar(ax, x0=587.85, y=2951.62, h=0.11):
    ax.add_patch(Rectangle((x0, y), 1.0, h, facecolor='black', edgecolor='black', lw=0.5, zorder=5))
    ax.add_patch(Rectangle((x0 + 1.0, y), 1.0, h, facecolor='white', edgecolor='black', lw=0.5, zorder=5))
    ax.text(x0, y + h + 0.12, '0', ha='center', va='bottom', fontsize=6.3, zorder=5)
    ax.text(x0 + 2.0, y + h + 0.12, '2 km', ha='center', va='bottom', fontsize=6.3, zorder=5)


def mask_outline(ax, mask, color='#3b3a37', lw=0.6, ls=(0, (2.2, 1.6))):
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=[ls],
               extent=EXTENT, origin='upper')


# --------------------------------------------------------------------------- Figure 4
def fig4(R, out, show_mask=True):
    W, H = 1635, 1315
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    D = R['D']
    panels = (('(a) 2003', R['U03']), ('(b) 2014', R['U14']), ('(c) 2025', R['U25']))
    xs = ((140, 571), (657, 1088), (1174, 1605))
    for i, ((title, U), (x0, x1)) in enumerate(zip(panels, xs)):
        ax = axes_px(fig, W, H, x0, x1, 69, 1117)
        ax.imshow(background(), extent=EXTENT, interpolation='nearest')
        ax.imshow(overlay([(U & D, URBAN, 1.0)]), extent=EXTENT, interpolation='nearest')
        if show_mask:
            mask_outline(ax, R['M'])
        style_map_ax(ax, ylabels=(i == 0))
        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=4)
        if i == 0:
            north_arrow(ax)
            scale_bar(ax)
    handles = [Patch(color=URBAN, label='Urban (civilian)')]
    if show_mask:
        handles.append(Patch(facecolor='none', edgecolor='#3b3a37', linestyle=(0, (2.2, 1.6)), lw=0.8,
                             label='Mountain / hill mask (terrain rule)'))
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 1 - 1205 / H), ncol=len(handles),
               frameon=False, fontsize=7, handlelength=2.0, handleheight=0.9, columnspacing=2.2)
    fig.text(0.5, 1 - 1270 / H, 'UTM zone 36N (km). Background: 2025 Landsat composite (true colour). '
             'Urban pixels inside the mask are excluded.' if show_mask else
             'UTM zone 36N (km). Background: 2025 Landsat composite (true colour).',
             ha='center', va='center', fontsize=6.0, color=NOTE)
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 6
def fig6(R, out, note='Civilian domain; desert road pixels and terrain-mask pixels excluded. UTM 36N (km).'):
    W, H = 1239, 1450
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    D = R['D']
    panels = (('(a) 2003–2014', R['U03'] & D, R['growth1']), ('(b) 2014–2025', R['U14'] & D, R['obs2']))
    for i, ((title, start, growth), (x0, x1)) in enumerate(zip(panels, ((140, 627), (724, 1210)))):
        ax = axes_px(fig, W, H, x0, x1, 69, 1252)
        ax.imshow(background(), extent=EXTENT, interpolation='nearest')
        ax.imshow(overlay([(start, URBAN_LIGHT, 1.0), (growth, NEW, 1.0)]), extent=EXTENT, interpolation='nearest')
        style_map_ax(ax, ylabels=(i == 0))
        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=4)
        if i == 0:
            north_arrow(ax)
            scale_bar(ax)
    fig.legend(handles=[Patch(color=URBAN_LIGHT, label='Urban at start of period'), Patch(color=NEW, label='Urban growth')],
               loc='center', bbox_to_anchor=(0.5, 1 - 1340 / H), ncol=2, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=2.2)
    fig.text(0.5, 1 - 1405 / H, note, ha='center', va='center', fontsize=6.0, color=NOTE)
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 8
def fig8(R, out):
    W, H = 1278, 1548
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    D = R['D']
    prob = np.ma.masked_where(~AOI, R['rf1']['prob'].astype(float))
    cmap = ListedColormap(PROB_COLS)
    norm = BoundaryNorm([0, 0.2, 0.4, 0.6, 0.8, 1.0], cmap.N)
    ax = axes_px(fig, W, H, 140, 627, 115, 1298)
    ax.imshow(background(), extent=EXTENT, interpolation='nearest')
    im = ax.imshow(prob, extent=EXTENT, cmap=cmap, norm=norm, interpolation='nearest', alpha=PROB_ALPHA)
    ax.imshow(overlay([(R['U03'] & D, AMBER, 1.0)]), extent=EXTENT, interpolation='nearest')
    style_map_ax(ax)
    ax.set_title('(a) Growth probability\n2003–2014', fontsize=8.5, fontweight='bold', pad=4, linespacing=1.15)
    north_arrow(ax)
    scale_bar(ax)
    ax2 = axes_px(fig, W, H, 724, 1210, 115, 1298)
    ax2.imshow(background(), extent=EXTENT, interpolation='nearest')
    ax2.imshow(overlay([(R['U14'] & D, URBAN_LIGHT, 1.0), (R['new_pred'], NEW, 1.0)]), extent=EXTENT,
               interpolation='nearest')
    style_map_ax(ax2, ylabels=False)
    ax2.set_title('(b) Predicted urban\n2025 (RF–CA)', fontsize=8.5, fontweight='bold', pad=4, linespacing=1.15)
    cax = axes_px(fig, W, H, 134, 604, 1398, 1424)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=5.6, length=2.5)
    cb.outline.set_linewidth(0.9)
    cb.ax.set_xticklabels(['0.0', '0.2', '0.4', '0.6', '0.8', '1.0'])
    fig.text(367 / W, 1 - 1503 / H, 'RF growth probability (rank use only)', ha='center', va='center', fontsize=6.2)
    fig.legend(handles=[Patch(color=AMBER, label='Urban 2003 (a)'), Patch(color=URBAN_LIGHT, label='Urban 2014 (b)'),
                        Patch(color=NEW, label='Predicted growth 2014–2025 (b)')],
               loc='upper left', bbox_to_anchor=(740 / W, 1 - 1352 / H), ncol=1, frameon=False, fontsize=6.3,
               handlelength=2.0, handleheight=0.9, labelspacing=0.55)
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 9
def fig9(R, out, model='RF-CA',
         note='2025 prediction (terrain rule) vs observed 2025 map (civilian evaluation domain). UTM 36N (km).'):
    W, H = 1635, 1538
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    D = R['D']
    obs, dom = R['obs2'], R['dom2']
    sim = R['new_pred'] & dom
    hits, misses, fas = sim & obs, obs & ~sim, sim & ~obs
    lay = overlay([(R['U14'] & D, GREY14, 1.0), (hits, HIT, 1.0), (misses, MISS, 1.0), (fas, FA, 1.0)])
    ax = axes_px(fig, W, H, 140, 663, 69, 1340)
    ax.imshow(background(), extent=EXTENT, interpolation='nearest')
    ax.imshow(lay, extent=EXTENT, interpolation='nearest')
    style_map_ax(ax)
    ax.set_title('(a) Whole study area', fontsize=8.5, fontweight='bold', pad=4)
    north_arrow(ax, y=0.915)
    scale_bar(ax)
    ax2 = axes_px(fig, W, H, 796, 1605, 350, 1059)
    ax2.imshow(background(), extent=EXTENT, interpolation='nearest')
    ax2.imshow(lay, extent=EXTENT, interpolation='nearest')
    ax2.set_xlim(588.0, 595.3)
    ax2.set_ylim(2956.0, 2962.4)
    for s in ax2.spines.values():
        s.set_color(FRAME)
    ax2.set_xticks([588, 589, 590, 591, 592, 593, 594, 595])
    ax2.set_yticks([2956, 2957, 2958, 2959, 2960, 2961, 2962])
    ax2.tick_params(labelsize=6.1)
    ax2.set_title('(b) City zone (enlarged)', fontsize=8.5, fontweight='bold', pad=4)
    n = lambda m: f'{int(m.sum()):,}'  # noqa: E731
    fig.legend(handles=[Patch(color=GREY14, label='Urban 2014'), Patch(color=HIT, label=f'Hits ({n(hits)})'),
                        Patch(color=MISS, label=f'Misses ({n(misses)})'), Patch(color=FA, label=f'False alarms ({n(fas)})')],
               loc='center', bbox_to_anchor=(0.5, 1 - 1428 / H), ncol=4, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8)
    fig.text(0.5, 1 - 1493 / H, note, ha='center', va='center', fontsize=6.0, color=NOTE)
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)
    return int(hits.sum()), int(misses.sum()), int(fas.sum())


# --------------------------------------------------------------------------- Figure 11
def fig11(R, out, demand):
    W, H = 1635, 1315
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    D = R['D']
    u25 = R['U25'] & D
    zone = R['c_flood'] | R['c_coast']
    titles = ('(a) Business as usual', '(b) Compact', '(c) Planned')
    for i, (name, title, (x0, x1)) in enumerate(zip(('BAU', 'Compact', 'Planned'), titles,
                                                     ((140, 571), (657, 1088), (1174, 1605)))):
        ax = axes_px(fig, W, H, x0, x1, 69, 1117)
        ax.imshow(background(), extent=EXTENT, interpolation='nearest')
        ax.imshow(overlay([(zone & AOI, CON_FILL, 0.85)]), extent=EXTENT, interpolation='nearest')
        new = R['maps35'][name] & ~R['U25'] & AOI
        ax.imshow(overlay([(u25, URBAN_LIGHT, 1.0), (new, NEW, 1.0)]), extent=EXTENT, interpolation='nearest')
        style_map_ax(ax, ylabels=(i == 0))
        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=4)
        if i == 0:
            north_arrow(ax)
            scale_bar(ax)
    fig.legend(handles=[Patch(color=URBAN_LIGHT, label='Urban 2025'), Patch(color=NEW, label='New urban 2025–2035'),
                        Patch(facecolor=CON_FILL, edgecolor=CON_EDGE, label='Wadi/flood zone + 200 m coastal setback')],
               loc='center', bbox_to_anchor=(0.5, 1 - 1205 / H), ncol=3, frameon=False, fontsize=7,
               handlelength=2.0, handleheight=0.9, columnspacing=1.8)
    fig.text(0.5, 1 - 1270 / H, f'Same model, start map and demand ({demand:,} cells) in all scenarios. UTM 36N (km).',
             ha='center', va='center', fontsize=6.0, color=NOTE)
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)
