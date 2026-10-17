# Expert labelling protocol - Safaga 2003

Expert (author) labels are used **only for training** the 2003 classifier. They are never used in the
independent stratified-random accuracy assessment. All labelling uses the 2003 Landsat TM composite and
the author's local knowledge; no modern imagery and no model output is shown.

## 1. Label definition (30 m majority rule)

- **U** (urban): built-up + paved surfaces cover > 50% of the 30 m pixel. Streets inside the built-up
  mass are urban.
- **N** (non-urban): everything else, including narrow roads crossing the desert, gravel plain, sabkha,
  rock and gardens.
- **X** (unsure): the point is discarded.

## 2. Grey-plain labelling (Step 10, `scripts/10_grey_plain_chips_2003.py`)

- Protocol fixed before any point was generated (CLAUDE.md): systematic grid inside the grey plain
  south-west of the city (UTM 36N x 590.4-593.0 km, y 2956.0-2959.4 km; flat plain connected to the
  city), defined from geography and terrain only. Spacing 300 m (the multiple of 30 m giving the count
  closest to 60); grid points closer than 90 m to an existing sample dropped -> 57 points.
- Sheet `grey_plain_chips_2003.pdf`: overview page and, per point, 630 x 630 m chips in true colour
  (B3-B2-B1) and false colour (B7-B4-B2), common min-max stretch over the plain (no target pixel
  clipped), target pixel framed.
- Result (author, 2026-10-13; basis "local knowledge + 2003 chips"): the plain held no buildings or
  built-up facilities in 2003 (gravel plain, sabkhas - e.g. the bright patch at point 33 - rock, and a
  road narrower than 30 m) -> **0 U, 56 N, 1 X** (point 57). File `grey_plain_labels_2003.csv`.

## 3. Local-knowledge context (author, 2026-10-13, verbatim)

> In 2003, the only built-up area in or near the east strip of the grey-plain window was a small
> neighbourhood called "Zarzara", located slightly west of the main road, opposite Safaga El-Balad in
> the south. The rest of the strip was not built-up in 2003.

Further local knowledge (author, 2026-10-13): the 2003 industrial area lies in the middle part of the
city, not in the north of the east strip.

## 4. Intra-rater check

- A random 20% of the 57 grey-plain points (11 points, seed 42), shuffled codes R01-R11
  (`grey_plain_intrarater_subset_2003.csv`; `scripts/10b_grey_plain_intrarater_2003.py`).
- Re-labelled blind by the author not before 2026-10-16, from a sheet that shows only the codes (no IDs,
  no first labels, no model output). The re-labels are compared with the original labels of 2026-10-13.
- Agreement measure: to be fixed before the re-labelling (proposed: percent agreement as the primary
  measure, Cohen's kappa only where defined, because almost all first labels are N).
- 6 of the 11 subset points also fall in the east-strip review (section 5); this repeated exposure is
  reported with the result.

## 5. Blind expert review (Step 12, `scripts/12_east_strip_review_2003.py`)

- Why: Step 11 found 33 GHSL-derived urban training samples (Step 5) inside the grey-plain window, next
  to grey-plain points labelled N - two reference sources disagreeing on the same surface. GHS_BUILT_S
  measures building footprint only, so urban samples from low-fraction GHSL cells are the least
  reliable for the 30 m majority rule.
- Review set (rules fixed before any review label; no label or model output used), union of:
  1. east strip: every training point of any source and class and every grey-plain point (N or X) with
     its pixel centre in x 592.2-593.3 km, y 2956.0-2959.4 km (the east strip of the window plus 300 m
     east of its edge) - 85 points: 55 Step 5 urban, 3 Step 5 desert_dark, 26 grey-plain N, 1 X;
  2. low GHSL fraction (author, 2026-10-13): every Step 5 urban sample whose GHSL source cell (the
     100 m cell holding the pixel centre) has a persistent built fraction min(f2000, f2005) < 0.3
     (0.203-0.3) - 51 samples (South 5, City 35, North-resorts 11), 8 of them already in set 1.
     Selection by GHSL fraction only, never by model errors; urban samples from cells >= 0.3 outside
     the east strip are not reviewed.
  Merged: **128 points**.
- Blinding: shuffled order (seed 42), codes C001-C128 (the earlier 85-point sheet with codes B01-B85 is
  superseded); the sheet shows no coordinates, source, previous label, other points or model output.
  The key `east_strip_review_KEY_2003.csv` is not opened before labelling.
- Sheet `east_strip_review_chips_2003.pdf` (32 pages): per code, 630 x 630 m chips (true colour, false
  colour B7-B4-B2; min-max stretch over the Step 10 plain pixels and all target pixels, so no target
  pixel is clipped) and a 3.8 x 3.8 km locator centred on the point (2003 true colour) with the point
  and the chip footprint.
- Labels: `east_strip_review_labels_2003.csv` (code, label, basis), U / N / X as in section 1.
- Application of the review labels (approved 2026-10-13; (a) and (b) confirmed by the author before any
  review label, key closed): grey-plain points take the blind label (U -> class 1, N -> class 0);
  X -> removed from training; Step 5 samples whose class the review confirms are kept; (a) the rule
  covers every point of the sheet; (b) a Step 5 sample contradicted by the review (opposite label or X)
  is removed, not converted to the opposite class; every change is logged in a mapping file (code,
  source, id, previous label, review label, action).
- Result (author, 2026-10-13): **U 41, N 30, X 57** of 128. Basis: "researcher local knowledge +
  interpretation key; AI-assisted visual pre-reading, reviewed and confirmed by the researcher".
- Interpretation key (researcher's local knowledge, 2003):
  - dark, mottled, red-brown texture (in B7-B4-B2) in the east of the southern zone, near the coast =
    old town (Safaga El-Balad / Zarzara), built-up in 2003 -> **U**;
  - homogeneous blue-grey surfaces, or dark areas in the west near the mountains = gravel / rock -> **N**;
  - dark blue round patches = industrial area that existed in 2003 -> **U**;
  - points on the boundary between zones -> **X**.
- Applied (Step 13, `Tables/13_review_changes_2003.csv`): Step 5 urban samples 98 -> 41 kept,
  8 removed (N), 49 removed (X); Step 5 desert_dark 3 kept; grey-plain points 26 N -> 19 N, 7 X
  (removed); point 57 stays X. 64 of the 128 labels changed.

## 6. Limitations

- GHS_BUILT_S measures building footprint only (not paved surfaces), so a GHSL built fraction is not a
  pixel-level majority measure; urban seeds and samples from GHSL cells are not guaranteed to be urban
  at 30 m (2003: 92% of the urban samples came from cells with building fraction < 0.5).
- The 43 review points outside the east strip are all urban samples by design, so their source and
  previous label can be inferred from their location (partial blinding for them).
- Single interpreter; the labels rely on the author's recollection of 2003 conditions and on 30 m
  Landsat chips, where mixed pixels make the majority rule hard to judge.
- The blind-review labels come from an AI-assisted visual pre-reading, reviewed and confirmed by the
  researcher; this is disclosed in the methodology. The AI pre-reading saw only the blind chips PDF
  (chips, locator, codes): no coordinates, no source and no model outputs, but it had general project
  context (e.g. that the seeds are concentrated in the city, and the Zarzara information), which may
  have favoured U in the city and near Zarzara.
- After the review few urban training samples remain outside the City zone (South 4, North-resorts 25).
