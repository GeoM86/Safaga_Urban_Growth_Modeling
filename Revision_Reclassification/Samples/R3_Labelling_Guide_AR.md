# Point labeling guide: Reclassifying built-up land in Safaga (2003 / 2014 / 2025)

This guide follows the preregistered protocol ([00_protocol.md](../00_protocol.md), section 4.4). If instructions differ, the protocol takes precedence.

---

## 1) Unit and rule for 30 meters

- Each point has a **yellow square 30 × 30 m**, representing the pixel for Landsat on the project grid.
- **Assess only the square's contents**, exclude the surrounding neighborhood.
- **Majority rule:** When buildings and paved surfaces together cover **more than 50%** of the square, label the point **U**. If less, label it **N**.
- Google Earth imagery may be offset several meters from the Landsat grid. **Label the square exactly as drawn**. Do not reposition it.

## 2) Classes

### U: built-up (built-up + paved > 50%)
Features that **count** toward 50%:
- **Buildings of any type:** houses, apartment blocks, hotels and resort buildings, mosques, schools, shops, factories, warehouses, hangars, port and industrial buildings.
- **Built structures:** tanks, swimming pools, concrete roofs and slabs, unfinished building frames and standing walls.
- **Paved surfaces:** asphalt or concrete streets, car parks, public squares, paved courtyards and plazas, paved sports courts, port quays and yards.

### N: non-built-up
Everything else, **including**:
- Sand and desert, gravel plains, rocks and mountains, wadi beds, sabkhas and saline ground, beaches.
- Vegetation: gardens, lawns, farms, palms, tree rows, **including within cities or resorts**.
- Water: sea, lakes, ponds.
- Leveled or excavated land without structures, bare foundation pits, dirt tracks, unpaved yards and parking lots.
- **walls enclosing vacant lots**, stockpiles on unpaved land, such as phosphate piles.

### X: Uncertain (exclude the point from training and accuracy assessment)
- Coverage close to 50% (roughly from 40 to 60%) with no clear decision.
- Poor image quality: blur, haze, cloud, or a mosaic seam crossing the square.
- No same-year Google Earth image, and imagery from Landsat is inconclusive.

> **X is preferable to a wrong label.** Incorrect labels mislead the model.

## 3) Common cases

| Case | Label |
|---|---|
| Desert road (typical paved width 8–15 m) crossing a square of 30 m | **N**, unless the road + adjacent buildings exceed 50% |
| Urban street with adjacent buildings within the square | usually **U** |
| Subdivided land with streets but no buildings | **N**, unless paved roads alone exceed 50% of the square |
| Resort: buildings + swimming pools + paved paths | count toward coverage. lawns, gardens and beaches **are excluded** |
| Buildings under construction | **U** if roofs, frames or walls cover more than 50%. Leveled or excavated land only = **N** |
| Paved port quay | **U**. phosphate stockpiles on bare soil = **N** |
| Urban edge with roughly half coverage | **X** |
| Point at sea | **N** |

## 4) Same-year imagery only

- Assign labels using **image Google Earth historical imagery from the same year** (for example from 1 January to 31 December 2003 for file 2003).
- **Never inspect imagery from a different year** for the same point, even for comparison.
- If same-year imagery is unavailable at a point, use the image from Landsat in color for the same year (file KMZ), record the source **Landsat**.

## 5) When using Landsat: judge by shape and texture, independently of color

image Landsat each pixel = entire square, so you see **one mixed color** for the square. Image colors also **vary between years and satellites**: image 2003 (Landsat 5) slightly brighter and bluer than 2014 and 2025. dark rock may resemble built-up land. Therefore:

- **rely primarily on texture and shape:**
  - Built-up texture **mottled, fine and regular**: blocks and intersecting streets, straight edges, right angles.
  - Gravel and sand plains **smooth and homogeneous** without a pattern.
  - Mountains and wadis **irregular branching patterns**, terrain shadows.
  - Sabkha **bright, smooth and flat** near the coast.
  - Water **dark and smooth**.
- **A thin line crossing vacant land** = road, therefore **N**.
- **Location:** Is the square part of a regular block connected to the city, or isolated on vacant land? Use permanent landmarks such as the main road and port.
- **Never rely on color alone.** If still uncertain, select **X**.

## 6) General rules

- Use only imagery from the target year, finish each year's file before starting the next.
- **Do not open folder `Samples/keys/`**, because it reveals point types. Open it only after submitting labels.
- Disable other layers in Google Earth, especially earlier built-up maps and roads.
- **Consistency check (intra-rater):** After submission allow 3 days at minimum. The researcher will prepare 10% of the points with new codes for relabeling without seeing the original answers. This check is for reporting only, and does not change labels.
