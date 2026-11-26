"""
Internal settings that are NOT published with the repository.

The mask of the restricted special-use area is INTERNAL ONLY: it is used to compute the civilian figures (urban area,
growth, calibration and validation domains) and is never displayed, labelled or exported as a layer. Its coordinates
are therefore kept in a local file that is excluded from version control (see .gitignore):

    local/restricted_area.json      {"boxes_utm36n": [[xmin, xmax, ymin, ymax], ...]}

Coordinates are EPSG:32636 metres. The first box is the provisional rectangle of Step 16; the following boxes are the
extension added in Step 24 (the full list is used from Step 24 onward). The file is provided by the author.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_FILE = ROOT / "local" / "restricted_area.json"


def restricted_boxes():
    """Return the internal restricted-area boxes as a tuple of (xmin, xmax, ymin, ymax)."""
    if not LOCAL_FILE.exists():
        raise SystemExit(
            "\n[STOP] local/restricted_area.json was not found. The restricted special-use area mask is internal and "
            "is not distributed with the repository; place the file provided by the author in the local/ folder "
            "(see docs/07_reproduce.md).")
    boxes = json.loads(LOCAL_FILE.read_text(encoding="utf-8"))["boxes_utm36n"]
    if not boxes or any(len(b) != 4 for b in boxes):
        raise SystemExit("\n[STOP] local/restricted_area.json: each box must be [xmin, xmax, ymin, ymax].")
    return tuple(tuple(float(v) for v in b) for b in boxes)


def protect_boxes_km():
    """Boxes (km, EPSG:32636) of the compact built-up facility in the north-west that the display clean-up keeps
    (Steps 41-51). They lie next to the internal mask, so they are read from the same local file:
    local/restricted_area.json -> "protect_boxes_km": [[xmin, xmax, ymin, ymax], ...]. Missing key -> no protection."""
    if not LOCAL_FILE.exists():
        return []
    boxes = json.loads(LOCAL_FILE.read_text(encoding="utf-8")).get("protect_boxes_km", [])
    return [tuple(float(v) for v in b) for b in boxes]
