"""Chart figures 3, 5, 7, 10 and 12 of the chapter (Arabic, right-to-left), drawn as SVG and rendered with Chromium."""
from charts import SVG, BLUE, ORANGE, GREEN, GREYLINE, GRID, AXIS, TXT, INK, legend_rtl, bar_panel, render, measure_texts

ZONES_AR = ['الجنوب', 'المدينة', ['الشمال', 'والمنتجعات']]


def fig3(vals, out):
    """vals: {'2003': [S, C, N], '2014': [...], '2025': [...]} (km2)."""
    W, H = 1990, 1070
    s = SVG(W, H)
    m = measure_texts([('2003', 34), ('2014', 34), ('2025', 34)])
    legend_rtl(s, [('2003', BLUE), ('2014', ORANGE), ('2025', GREEN)], y=60, x_center=995, size=34, measure=m)
    bar_panel(s, 75, 1805, 130, 895, ZONES_AR,
              [('2003', BLUE, vals['2003']), ('2014', ORANGE, vals['2014']), ('2025', GREEN, vals['2025'])],
              ymax=11, yticks=range(0, 12), tick_fmt=lambda t: f'{t:d}', value_fmt=lambda v: f'{v:.2f}', bar_w=115,
              gap=5, cat_y=944, cat_line=43, cat_size=32, ytitle='المساحة (كم²)', ytitle_x=1915, value_pad=13)
    return s, out


def fig5(vals, out, ymax=4.5, step=0.5):
    """vals: {'p1': [S, C, N], 'p2': [S, C, N]} (km2)."""
    W, H = 1993, 1070
    s = SVG(W, H)
    m = measure_texts([('2003–2014', 34), ('2014–2025', 34)])
    legend_rtl(s, [('2003–2014', BLUE), ('2014–2025', ORANGE)], y=60, x_center=996, size=34, measure=m)
    n = int(round(ymax / step))
    bar_panel(s, 78, 1808, 130, 895, ZONES_AR, [('p1', BLUE, vals['p1']), ('p2', ORANGE, vals['p2'])],
              ymax=ymax, yticks=[i * step for i in range(n + 1)], tick_fmt=lambda t: f'{t:.1f}',
              value_fmt=lambda v: f'{v:.2f}', bar_w=115, gap=5, cat_y=944, cat_line=43, cat_size=32,
              ytitle='النمو (كم²)', ytitle_x=1918, value_pad=13)
    return s, out


DRIVERS_AR = [['المسافة', 'إلى العمران'], 'الانحدار', ['المسافة', 'إلى الميناء'], ['المسافة', 'إلى الساحل'],
              ['المسافة', 'إلى الطرق']]


def fig7(order, p1, p1sd, p2, p2sd, out, ymax=0.22, step=0.02):
    """Drivers in display order (first = rightmost): order = list of driver keys; p1/p2 dicts of mean, sd."""
    names = {'dist_urban': DRIVERS_AR[0], 'slope': DRIVERS_AR[1], 'dist_port': DRIVERS_AR[2],
             'dist_coast': DRIVERS_AR[3], 'dist_roads': DRIVERS_AR[4]}
    W, H = 2240, 1070
    s = SVG(W, H)
    m = measure_texts([('2003–2014', 34), ('2014–2025', 34)])
    legend_rtl(s, [('2003–2014', BLUE), ('2014–2025', ORANGE)], y=60, x_center=1110, size=34, measure=m)
    n = int(round(ymax / step))
    bar_panel(s, 75, 1997, 129, 889, [names[k] for k in order],
              [('p1', BLUE, [p1[k] for k in order]), ('p2', ORANGE, [p2[k] for k in order])],
              ymax=ymax, yticks=[round(i * step, 2) for i in range(n + 1)], tick_fmt=lambda t: f'{t:.2f}',
              value_fmt=lambda v: f'{v:.3f}', bar_w=99, gap=6,
              errors=[[p1sd[k] for k in order], [p2sd[k] for k in order]],
              cat_y=938, cat_line=43, cat_size=32, ytitle='انخفاض AUC عند التبديل', ytitle_x=2160, value_pad=13, ytitle_size=34)
    return s, out


def fig10(fom, multi, out, fom_max=0.30):
    """fom: {'calib': (rfca, prf), 'valid': (rfca, prf), 'valid_nj': (rfca, prf)};
    multi: {'RF-CA': [30, 90, 150 m %], 'P_RF only': [...], 'no change': [...]}"""
    W, H = 2855, 1075
    s = SVG(W, H)
    # (a) right panel: FoM bars
    s.text(2113, 68, '(أ) مؤشر FoM في المعايرة والتحقق', size=34, color=INK, weight='bold', rtl=True)
    m = measure_texts([('RF–CA', 32), ('الاحتمالية وحدها', 32), ('بلا تغيير (مرجع)', 32)])
    legend_rtl(s, [('RF–CA', BLUE), ('الاحتمالية وحدها', ORANGE)], y=115, x_center=2115, size=32, sw=34, measure=m)
    cats = [['المعايرة', '2003–2014'], ['التحقق', '2025'], ['التحقق دون', 'التقاطع الغربي']]
    keys = ['calib', 'valid', 'valid_nj']
    bar_panel(s, 1442, 2638, 185, 900, cats, [('RF-CA', BLUE, [fom[k][0] for k in keys]),
                                             ('P_RF', ORANGE, [fom[k][1] for k in keys])],
              ymax=fom_max, yticks=[round(i * 0.05, 2) for i in range(int(round(fom_max / 0.05)) + 1)],
              tick_fmt=lambda t: f'{t:.2f}',
              value_fmt=lambda v: f'{v:.3f}', bar_w=110, gap=5, cat_y=950, cat_line=43, cat_size=32,
              ytitle=None, value_pad=13)
    s.text(2810, 542, 'FoM', size=30, rotate=-90)
    # (b) left panel: multi-resolution agreement lines
    s.text(695, 68, '(ب) التطابق متعدد الدقات (تحقق 2025)', size=34, color=INK, weight='bold', rtl=True)
    legend_rtl(s, [('RF–CA', (BLUE, None)), ('الاحتمالية وحدها', (ORANGE, None)), ('بلا تغيير (مرجع)', (GREYLINE, '16 10'))],
               y=115, x_right=1125, size=32, sw=58, gap_sw=14, gap_item=40, line_items=True, measure=m)
    x0, x1, yt, yb = 105, 1135, 185, 930
    lo, hi = multi['_range']
    ny = lambda v: yb - (v - lo) / (hi - lo) * (yb - yt)  # noqa: E731
    t = lo
    while t <= hi + 1e-9:
        y = ny(t)
        s.line(x0, y, x1, y, GRID if abs(t - lo) > 1e-9 else AXIS, width=2 if abs(t - lo) > 1e-9 else 2.5)
        s.text(x1 + 20, y + 30 * 0.36, f'{t:.1f}%', size=30, anchor='start')
        t += multi.get('_step', 1.0)
    xs = [x0 + 75, (x0 + x1) / 2, x1 - 75]
    for lab, x in zip(('30 m', '90 m', '150 m'), xs):
        s.text(x, yb + 52, lab, size=30, color=INK)
    s.text((x0 + x1) / 2, yb + 110, 'حجم الخلية عند المقارنة', size=30, rtl=True)
    s.text(1318, (yt + yb) / 2, 'نسبة التطابق', size=30, rtl=True, rotate=-90)
    for key, col, dash in (('no change', GREYLINE, '16 10'), ('P_RF only', ORANGE, None), ('RF-CA', BLUE, None)):
        pts = [(x, ny(v)) for x, v in zip(xs, multi[key])]
        s.polyline(pts, col, width=5.5, dash=dash)
        for x, y in pts:
            s.circle(x, y, 10.5, col)
    # point labels: multi['_labels'] = {key: [(index, 'above' | 'below'), ...]}
    for key in ('RF-CA', 'P_RF only', 'no change'):
        v = multi[key]
        for idx, pos in multi['_labels'].get(key, []):
            s.text(xs[idx], ny(v[idx]) + (-22 if pos == 'above' else 44), f'{v[idx]:.1f}%', size=28)
    return s, out


def fig12(con, infill, patches, out, con_max=2.5, con_step=0.5, patch_max=700, patch_step=100, infill_max=50):
    """con: {'flood': (bau, compact, planned), 'coast': (...)} km2; infill/patches: (bau, compact, planned)."""
    W, H = 3045, 1085
    s = SVG(W, H)
    m = measure_texts([('استمرار الاتجاه (BAU)', 34), ('النمو المدمج', 34), ('النمو المخطط', 34)])
    legend_rtl(s, [('استمرار الاتجاه (BAU)', BLUE), ('النمو المدمج', ORANGE), ('النمو المخطط', GREEN)],
               y=58, x_right=2995, size=34, sw=34, measure=m)
    ser = lambda vals: [('BAU', BLUE, [v[0] for v in vals]), ('Compact', ORANGE, [v[1] for v in vals]),  # noqa: E731
                        ('Planned', GREEN, [v[2] for v in vals])]
    # (a) right panel
    s.text(2410, 135, '(أ) النمو داخل نطاقات القيود (كم²)', size=36, color=INK, weight='bold', rtl=True)
    n = int(round(con_max / con_step))
    bar_panel(s, 1855, 2845, 195, 910, ['نطاق الأودية والسيول' if False else ['نطاق الأودية', 'والسيول'], ['حرم الشاطئ', '(200 م)']],
              ser([con['flood'], con['coast']]), ymax=con_max, yticks=[round(i * con_step, 2) for i in range(n + 1)],
              tick_fmt=lambda t: f'{t:.1f}', value_fmt=lambda v: f'{v:.2f}', bar_w=99, gap=6, cat_y=958,
              cat_line=43, cat_size=32, value_pad=13)
    s.text(2985, 552, 'كم²', size=30, rtl=True, rotate=-90)
    # (b) middle panel
    s.text(1350, 135, '(ب) النمو في خلايا الملء الداخلي (%)', size=36, color=INK, weight='bold', rtl=True)
    bar_panel(s, 965, 1620, 195, 985, [''], ser([infill]), ymax=infill_max,
              yticks=list(range(0, infill_max + 1, 10)), tick_fmt=lambda t: f'{t:d}', value_fmt=lambda v: f'{v:.1f}',
              bar_w=130, gap=5, value_pad=13)
    s.text(1735, 590, '%', size=30, rotate=-90)
    # (c) left panel
    s.text(455, 135, '(ج) عدد البقع العمرانية الجديدة', size=36, color=INK, weight='bold', rtl=True)
    n = int(round(patch_max / patch_step))
    bar_panel(s, 75, 705, 195, 985, [''], ser([patches]), ymax=patch_max,
              yticks=[i * patch_step for i in range(n + 1)], tick_fmt=lambda t: f'{t:d}', value_fmt=lambda v: f'{v:.0f}',
              bar_w=130, gap=5, value_pad=13)
    s.text(850, 590, 'بقعة', size=30, rtl=True, rotate=-90)
    return s, out
