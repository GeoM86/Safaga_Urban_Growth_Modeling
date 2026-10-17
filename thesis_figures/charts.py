"""RTL Arabic bar / line charts (Figures 3, 5, 7, 10, 12) drawn as SVG and rendered with Chromium, matching the
original thesis charts (DejaVu Sans, palette #2a78d6 / #eb6834 / #1baf7a, y axis on the right)."""
from html import escape

BLUE, ORANGE, GREEN, GREYLINE = '#2a78d6', '#eb6834', '#1baf7a', '#898781'
GRID, AXIS, TXT, INK = '#e6e5e1', '#a9a7a1', '#52514e', '#0b0b0b'
FONT = "'DejaVu Sans', sans-serif"


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, s, size=30, color=TXT, anchor='middle', rtl=False, weight='normal', rotate=None,
             baseline='alphabetic'):
        attrs = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}"'
        attrs += f' dominant-baseline="{baseline}"'
        if rtl:
            attrs += ' direction="rtl" unicode-bidi="embed"'
        if rotate is not None:
            attrs += f' transform="rotate({rotate} {x:.1f} {y:.1f})"'
        self.add(f'<text {attrs}>{escape(s)}</text>')

    def line(self, x0, y0, x1, y1, color, width=2, dash=None, cap='butt'):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.add(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" '
                 f'stroke-width="{width}" stroke-linecap="{cap}"{d}/>')

    def bar(self, x, y_top, w, y_base, color, r=7):
        h = y_base - y_top
        if h <= 0.5:
            return
        r = min(r, h, w / 2)
        p = (f'M{x:.1f},{y_base:.1f} L{x:.1f},{y_top + r:.1f} Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f} '
             f'L{x + w - r:.1f},{y_top:.1f} Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f} L{x + w:.1f},{y_base:.1f} Z')
        self.add(f'<path d="{p}" fill="{color}"/>')

    def swatch(self, x, y, s, color, r=7):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{s}" height="{s}" rx="{r}" fill="{color}"/>')

    def circle(self, x, y, r, color, stroke='white', sw=3):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"/>')

    def polyline(self, pts, color, width=4, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        p = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        self.add(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" '
                 f'stroke-linejoin="round" stroke-linecap="round"{d}/>')

    def html(self):
        body = '\n'.join(self.items)
        return (f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;background:#fff}}'
                f'svg text{{font-family:{FONT}}}</style></head><body>'
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}"><rect width="100%" height="100%" fill="#fff"/>{body}</svg></body></html>')


def legend_rtl(svg, items, y, x_center=None, x_right=None, size=32, sw=34, gap_item=48, gap_sw=12, color=TXT,
               line_items=False, measure=None):
    """Legend items in RTL order (first item at the right). Each item = swatch at the right of its text.
    `measure(text, size)` returns the text width in px (computed in the browser beforehand)."""
    widths = [measure(t, size) for t, _ in items]
    item_w = [sw + gap_sw + w for w in widths]
    total = sum(item_w) + gap_item * (len(items) - 1)
    right = x_right if x_right is not None else x_center + total / 2
    for (t, c), iw, w in zip(items, item_w, widths):
        if line_items:
            col, dash = c
            svg.line(right - sw - 4, y, right, y, col, width=5, dash=dash)
        else:
            svg.swatch(right - sw, y - sw / 2, sw, c)
        svg.text(right - sw - gap_sw, y + size * 0.36, t, size=size, color=color, anchor='start', rtl=True)
        right -= iw + gap_item


def bar_panel(svg, x0, x1, y_top, y_base, categories, series, ymax, yticks, tick_fmt, value_fmt, bar_w, gap=5,
              errors=None, tick_x_pad=20, tick_size=30, value_size=30, cat_size=30, cat_y=None, ytitle=None,
              ytitle_x=None, value_pad=10, group_frac=None, cat_line=38, ytitle_size=33):
    """Grouped bars, categories and series in logical order (first = rightmost)."""
    ny = lambda v: y_base - (v / ymax) * (y_base - y_top)  # noqa: E731
    for t in yticks:
        y = ny(t)
        svg.line(x0, y, x1, y, GRID if t != 0 else AXIS, width=2 if t != 0 else 2.5)
        svg.text(x1 + tick_x_pad, y + tick_size * 0.36, tick_fmt(t), size=tick_size, anchor='start')
    n = len(categories)
    band = (x1 - x0) / n
    k = len(series)
    gw = k * bar_w + (k - 1) * gap
    for i, cat in enumerate(categories):
        cx = x1 - (i + 0.5) * band                      # first category at the right
        right = cx + gw / 2
        for j, (name, color, vals) in enumerate(series):
            bx = right - (j + 1) * bar_w - j * gap        # first series rightmost
            v = vals[i]
            if v is None:
                continue
            svg.bar(bx, ny(v), bar_w, y_base, color)
            top = ny(v)
            if errors is not None:
                e = errors[j][i]
                ex = bx + bar_w / 2
                svg.line(ex, ny(v - e), ex, ny(v + e), '#111111', width=2.6)
                svg.line(ex - 9, ny(v + e), ex + 9, ny(v + e), '#111111', width=2.6)
                svg.line(ex - 9, ny(v - e), ex + 9, ny(v - e), '#111111', width=2.6)
                top = ny(v + e)
            svg.text(bx + bar_w / 2, top - value_pad, value_fmt(v), size=value_size)
        lines = cat if isinstance(cat, (list, tuple)) else [cat]
        for li, s in enumerate(lines):
            svg.text(cx, (cat_y or y_base + 48) + li * cat_line, s, size=cat_size, color=INK, rtl=True)
    if ytitle:
        svg.text(ytitle_x, (y_top + y_base) / 2, ytitle, size=ytitle_size, rtl=True, rotate=-90)


def render(svgs, size_check=True):
    """Render a list of (SVG, out_path) with Chromium (exact pixel size)."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        for svg, out in svgs:
            pg = b.new_page(viewport={'width': svg.w, 'height': svg.h}, device_scale_factor=1)
            pg.set_content(svg.html())
            pg.wait_for_timeout(150)
            pg.screenshot(path=out, clip={'x': 0, 'y': 0, 'width': svg.w, 'height': svg.h})
            pg.close()
        b.close()


_MEASURE_CACHE = {}


def measure_texts(texts):
    """Measure text widths (px) in Chromium with the chart font; texts = list of (text, size)."""
    from playwright.sync_api import sync_playwright
    todo = [t for t in texts if t not in _MEASURE_CACHE]
    if todo:
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            items = ''.join(f'<svg width="4000" height="200"><text id="t{i}" x="0" y="100" font-size="{s}" '
                            f'direction="rtl" unicode-bidi="embed" style="font-family:{FONT}">{escape(t)}</text></svg>'
                            for i, (t, s) in enumerate(todo))
            pg.set_content(f'<html><body>{items}</body></html>')
            for i, key in enumerate(todo):
                _MEASURE_CACHE[key] = pg.evaluate(f'document.getElementById("t{i}").getComputedTextLength()')
            b.close()
    return lambda t, s: _MEASURE_CACHE[(t, s)]
