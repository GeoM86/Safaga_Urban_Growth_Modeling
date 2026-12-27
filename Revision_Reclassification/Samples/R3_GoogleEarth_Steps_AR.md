# Quick guide: Labeling in Google Earth Pro and completing the CSV

## Files (in `Revision_Reclassification/Samples/`)

| Year | Points (KML) | Label file (CSV) | Background Landsat for reference (KMZ) |
|---|---|---|---|
| 2003 | `training_2003_R3a.kml` (801 points) | `training_2003_R3a_labels.csv` | `../2003/Safaga_TrueColor_2003.kmz` |
| 2014 | `training_2014_R3a.kml` (847 points) | `training_2014_R3a_labels.csv` | `../2014/Safaga_TrueColor_2014.kmz` |
| 2025 | `training_2025_R3a.kml` (850 points) | `training_2025_R3a_labels.csv` | `../2025/Safaga_TrueColor_2025.kmz` |

---

## A) Opening the points file
1. Open Google Earth Pro, then **File > Open** (or Ctrl+O), select file type **KML**, choose the corresponding year.
2. The file appears in the panel **Places** under **Temporary Places**. Expand the folder to see the ordered codes (T03-0001, T03-0002, ...).
3. In the panel **Layers** at bottom left, **uncheck all layers**: Borders and Labels and Roads and 3D Buildings and Photos and others.
4. **Double-click any code** to fly to the point at approximately 250 m. The yellow square outlines the pixel to label.

## B) Historical imagery: Confirm the image year
1. Click the **clock icon** on the toolbar (Show historical imagery), or use **View > Historical Imagery**.
2. A timeline appears at top left. **Each tick represents an available image date for this location.**
3. Drag the slider to a tick **within the target year** (for example any date in 2003 for file 2003).
4. **Verify the date:** Center the square on screen, check **Imagery Date** in the bottom bar. It must match the target year.
   - Google Earth Dates use US format (month/day/year), for example 5/12/2003 means 12 May 2003. **enter it in CSV as follows: 2003-05-12.**
   - If the date below falls outside the year (because that year's imagery misses this spot), there is no same-year image at this point. **follow Step (C).**
5. If multiple images exist for that year, choose the clearest view of the square. **Do not move to another year.**

## C) Fallback to Landsat (only when same-year imagery is unavailable)
1. **File > Open** and open `Safaga_TrueColor_<Year>.kmz` for **the same year**.
2. ensure it is checked in Places. Select it and adjust transparency using the slider below Places.
3. Judge **by shape, texture and location, independently of color** (guide, section 5). Each pixel in this image = yellow square.
4. in CSV: `image_source = Landsat` and `image_date = composite`.
5. When finished, uncheck the KMZ to avoid obscuring imagery from Google Earth at the next point.

## D) Completing the CSV file

| column | What to enter |
|---|---|
| `code` | **leave unchanged** (already populated) |
| `label` | `U` or `N` or `X` (uppercase English letters) |
| `image_source` | `GE` or `Landsat` |
| `image_date` | For GE: `YYYY-MM-DD` (for example `2003-05-12`). For Landsat: `composite` |
| `notes` | optional, Arabic is also acceptable |

- **Before entering dates in Excel** select the column `image_date`, then **Format Cells > Text**, so Excel preserves the date format. Alternatively, prefix the date with `'`. Alternatively, complete the file in Notepad or VS Code.
- **Saving:** **File > Save As > CSV UTF-8 (Comma delimited)** keep the filename. Do not delete rows or edit codes.
- After submission, the script checks the file, and stops with an explanation if it finds errors: invalid character, date from another year, missing code.

## Practical tips
- Follow code order. Codes are randomized, so the view jumps between locations, by design.
- About 100 points per session. Each year takes roughly 4–5 hours.
- Set the tilt to zero for a vertical view of the square. For measurements, use **Tools > Ruler**.
- **Do not open folder `Samples/keys/`** before submitting labels.
