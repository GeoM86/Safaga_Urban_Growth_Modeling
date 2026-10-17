"""Minimal GIS writers without GDAL: GeoTIFF (georeferencing copied from a reference GeoTIFF, optional colour
table), raster attribute tables (.tif.vat.dbf), ESRI shapefiles (polygons) and an exact raster-to-polygon tracer."""
import datetime
import struct
from collections import defaultdict

import numpy as np
import tifffile

GEO_TAGS = (33550, 33922, 34735, 34736, 34737)
PRJ_32636 = ('PROJCS["WGS_1984_UTM_Zone_36N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
             'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
             'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],'
             'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",33.0],PARAMETER["Scale_Factor",0.9996],'
             'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')


def hex2rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def geotags(ref_path):
    with tifffile.TiffFile(ref_path) as tf:
        tags = tf.pages[0].tags
        return [(c, tags[c].dtype, tags[c].count, tags[c].value, True) for c in GEO_TAGS if c in tags]


def write_geotiff(path, arr, ref_path, nodata, colors=None, description=None):
    """colors: {value: '#rrggbb'} -> embedded TIFF colour table (uint8 single band only)."""
    extra = geotags(ref_path) + [(42113, 's', 0, str(nodata), True)]
    kw = dict(compression='zlib', extratags=extra, metadata=None)
    if description:
        kw['description'] = description
    if colors is not None:
        assert arr.dtype == np.uint8
        cmap = np.full((3, 256), 65535, np.uint16)           # unused entries white
        for v, h in colors.items():
            r, g, b = hex2rgb(h)
            cmap[:, v] = (r * 257, g * 257, b * 257)
        kw.update(photometric='palette', colormap=cmap)
    elif arr.ndim == 3:
        kw.update(photometric='rgb', planarconfig='contig')
    else:
        kw.update(photometric='minisblack')
    tifffile.imwrite(path, arr, **kw)


# ------------------------------------------------------------------ dBASE III
def write_dbf(path, fields, records):
    """fields: [(name, 'C'|'N', width, decimals)], records: list of tuples."""
    now = datetime.date.today()
    hdr_len = 32 + 32 * len(fields) + 1
    rec_len = 1 + sum(f[2] for f in fields)
    out = bytearray(struct.pack('<BBBBIHH20x', 3, now.year - 1900, now.month, now.day, len(records), hdr_len, rec_len))
    for name, typ, width, dec in fields:
        out += struct.pack('<11sc4xBB14x', name.encode('ascii')[:10], typ.encode('ascii'), width, dec)
    out += b'\r'
    for rec in records:
        out += b' '
        for (name, typ, width, dec), v in zip(fields, rec):
            if typ == 'N':
                s = (f'{v:.{dec}f}' if dec else str(int(v))).rjust(width)
            else:
                s = str(v).ljust(width)
            b = s.encode('utf-8')
            assert len(b) <= width, (name, v)
            out += b.ljust(width, b' ')
    out += b'\x1a'
    open(path, 'wb').write(bytes(out))


def write_vat(tif_path, arr, labels, nodata):
    """ArcGIS raster attribute table for a GeoTIFF: <name>.tif.vat.dbf with Value, Count, Class."""
    vals, counts = np.unique(arr[arr != nodata], return_counts=True)
    recs = [(int(v), int(c), labels.get(int(v), '')) for v, c in zip(vals, counts)]
    write_dbf(str(tif_path) + '.vat.dbf', [('Value', 'N', 6, 0), ('Count', 'N', 10, 0), ('Class', 'C', 60, 0)], recs)
    return recs


# ------------------------------------------------------------------ raster -> polygons (exact pixel edges)
def trace_rings(mask, xmin, ymax, pixel):
    """Rings of the mask boundary along pixel edges; outer rings clockwise, holes counter-clockwise (y up),
    as the shapefile specification requires. Diagonal pixel contacts are kept separate (4-connectivity)."""
    m = np.pad(mask.astype(bool), 1)
    edges = defaultdict(list)          # start vertex -> list of end vertices; vertices in (col, row) corner units
    rr, cc = np.nonzero(m)
    for r, c in zip(rr, cc):
        if not m[r - 1, c]:
            edges[(c, r)].append((c + 1, r))            # top, eastward
        if not m[r, c + 1]:
            edges[(c + 1, r)].append((c + 1, r + 1))    # right, southward
        if not m[r + 1, c]:
            edges[(c + 1, r + 1)].append((c, r + 1))    # bottom, westward
        if not m[r, c - 1]:
            edges[(c, r + 1)].append((c, r))            # left, northward
    rings = []

    def turn_order(d_in, candidates, v):
        # prefer a right turn (keeps the interior pixel on the right), then straight, then left
        dx, dy = d_in
        right = (-dy, dx)            # in (col, row) with row down: right of (dx, dy) is (-dy, dx)
        straight = (dx, dy)
        left = (dy, -dx)
        def key(w):
            d = (w[0] - v[0], w[1] - v[1])
            return {right: 0, straight: 1, left: 2}.get(d, 3)
        return sorted(candidates, key=key)

    while edges:
        start = next(iter(edges))
        ring = [start]
        prev = start
        cur = edges[start].pop(0)
        if not edges[start]:
            del edges[start]
        while cur != start:
            ring.append(cur)
            cands = edges.get(cur)
            d_in = (cur[0] - prev[0], cur[1] - prev[1])
            nxt = turn_order(d_in, cands, cur)[0]
            cands.remove(nxt)
            if not cands:
                del edges[cur]
            prev, cur = cur, nxt
        ring.append(start)
        # drop collinear vertices
        simp = [ring[0]]
        for i in range(1, len(ring) - 1):
            a, b, c2 = simp[-1], ring[i], ring[i + 1]
            if (b[0] - a[0]) * (c2[1] - b[1]) - (b[1] - a[1]) * (c2[0] - b[0]) != 0:
                simp.append(b)
        simp.append(ring[-1])
        # to map coordinates (pad offset 1)
        rings.append([(xmin + (c - 1) * pixel, ymax - (r - 1) * pixel) for c, r in simp])
    return rings


def signed_area(ring):
    a = 0.0
    for (x1, y1), (x2, y2) in zip(ring[:-1], ring[1:]):
        a += x1 * y2 - x2 * y1
    return a / 2.0                 # > 0 counter-clockwise (y up)


# ------------------------------------------------------------------ shapefile (polygon)
def write_polygon_shapefile(base, records, fields, prj=PRJ_32636):
    """records: list of (rings, attrs); rings in map coordinates (closed)."""
    shp = bytearray()
    shx = bytearray()
    allx = [x for rings, _ in records for ring in rings for x, _ in ring]
    ally = [y for rings, _ in records for ring in rings for _, y in ring]
    bbox = (min(allx), min(ally), max(allx), max(ally))
    contents = []
    for rings, _ in records:
        xs = [x for ring in rings for x, _ in ring]
        ys = [y for ring in rings for _, y in ring]
        npts = sum(len(r) for r in rings)
        c = struct.pack('<i4d2i', 5, min(xs), min(ys), max(xs), max(ys), len(rings), npts)
        off = 0
        for ring in rings:
            c += struct.pack('<i', off)
            off += len(ring)
        for ring in rings:
            for x, y in ring:
                c += struct.pack('<2d', x, y)
        contents.append(c)
    shp_len = 50 + sum(4 + len(c) // 2 for c in contents)
    shx_len = 50 + 4 * len(contents)

    def header(length):
        return struct.pack('>7i', 9994, 0, 0, 0, 0, 0, length) + struct.pack('<2i', 1000, 5) + \
            struct.pack('<8d', *bbox, 0.0, 0.0, 0.0, 0.0)
    shp += header(shp_len)
    shx += header(shx_len)
    offset = 50
    for i, c in enumerate(contents, 1):
        shp += struct.pack('>2i', i, len(c) // 2) + c
        shx += struct.pack('>2i', offset, len(c) // 2)
        offset += 4 + len(c) // 2
    open(base + '.shp', 'wb').write(bytes(shp))
    open(base + '.shx', 'wb').write(bytes(shx))
    write_dbf(base + '.dbf', fields, [attrs for _, attrs in records])
    open(base + '.prj', 'w').write(prj)
    open(base + '.cpg', 'w').write('UTF-8')


def read_polygon_shapefile(base):
    """Small reader used to check the writer: returns [(rings, n_points)]."""
    data = open(base + '.shp', 'rb').read()
    pos, out = 100, []
    while pos < len(data):
        _, clen = struct.unpack('>2i', data[pos:pos + 8])
        c = data[pos + 8:pos + 8 + clen * 2]
        st, x0, y0, x1, y1, nparts, npts = struct.unpack('<i4d2i', c[:44])
        parts = struct.unpack(f'<{nparts}i', c[44:44 + 4 * nparts])
        pts = np.frombuffer(c[44 + 4 * nparts:], '<f8').reshape(-1, 2)
        bounds = list(parts) + [npts]
        out.append([pts[bounds[k]:bounds[k + 1]] for k in range(nparts)])
        pos += 8 + clen * 2
    return out
