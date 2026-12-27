# Semi-automated root length measurement

Measures seedling root lengths from plate scans. The script finds the plates and
the **start** of each root; you click each root's **tip**; it traces the root
between the two points and records the length.

## Requirements

- Python 3.11 or newer
- A desktop session (the script opens a window you click in)

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Input images

Put scans in `step_1_input/`. Supported types: `.jpg`, `.jpeg`, `.png`, `.tif`,
`.tiff`, `.bmp`.

The script assumes:

- bright plates on a dark background
- two roughly square plates per scan, one above the other, with a white tape border
- one row of seedlings per plate, normally 8 (more can be added by hand)
- a scan resolution of **314 pixels per cm**

If your resolution differs, change `ORIGINAL_PPCM` (pixels per cm) and
`PX_PER_MM` (pixels per mm) at the top of `step_1-2.py`. Otherwise every length
will be wrong.

## Usage

Measure every plate that has not been measured yet:

```bash
python step_1-2.py
```

Measure or re-measure one scan (both of its plates):

```bash
python step_1-2.py my_image.jpg
```

The argument can be a path, or the name of a file in `step_1_input/`.

### Measuring a plate

A window opens for each plate and walks through the roots left to right. The
current root's detected start is circled. The help box is in the bottom left.

1. Click the tip of the current root. The traced path and its length appear.
2. Check that the path follows the root. Click again to move the tip.
3. Press `Enter` to confirm and move to the next root.
4. After the last root, press `Enter` again to save the plate.

If a plate has more than 8 seedlings, press `a` when you reach the extra one
(or after root 8 if it is the rightmost). Then click its top and its tip. The
roots after it are renumbered, so numbering stays left to right.

If no start was detected for a lane, your first click sets the start (top of the
root) and your second sets the tip.

| Key | Action |
| --- | --- |
| click | Set or move the tip of the current root |
| `Enter` | Confirm the root; after the last root, save the plate |
| `u` | Clear the tip; press again to go back to the previous root |
| `n` | No root in this lane |
| `s` | Set the start yourself, then click the top of the root |
| `a` | Add a root before the current one (`u` removes it again) |
| `Esc` | Skip this plate without saving it |
| `q` | Quit; plates already saved are kept |

Closing the window also quits.

### Stopping and resuming

Results are written after every plate. Running the script again skips plates
already in `results/root_lengths.csv`, so you continue where you left off.

## How it works

1. **Crop** the scan to the region containing the plates.
2. **Split** it into top and bottom plates, cropped inside the tape border. If
   two plate shapes are not found, the crop is cut in half horizontally and a
   warning is printed.
3. **Detect starts.** Each plate is divided into 8 lanes and the top of the best
   root candidate in each lane is taken as its start.
4. **Trace.** A least-cost path runs from the start to your click, preferring the
   root centerline. The click snaps to the centerline if one is within 40 px.
   Length is measured along the path, sampled every 10 px so that pixel
   stair-stepping does not inflate it.

## Output

| Path | Contents |
| --- | --- |
| `step_1_output_full/` | Cropped scan (`*_intermediate.png`) |
| `step_1_output_half/` | One image per plate (`*_plate_top.png`, `*_plate_bottom.png`) |
| `results/root_lengths.csv` | One row per lane |
| `results/overlays/` | Each saved plate with the traced roots drawn on it |

These images are large (about 80 MB per scan across the two `step_1_output_*`
folders) and are not tracked by git.

If a scan's two plate images already exist, steps 1 and 2 are skipped. Delete
them from `step_1_output_half/` to split that scan again.

### CSV columns

| Column | Meaning |
| --- | --- |
| `source_image` | Scan name plus `-A` (top plate) or `-B` (bottom plate) |
| `lane_id` | 1 to 8 (higher if roots were added), left to right |
| `start_x`, `start_y` | Root start, in plate image pixels |
| `tip_x`, `tip_y` | Root tip, in plate image pixels |
| `status` | `OK`, `Too small` (under 5 mm) or `No measurable root` |
| `measurement` | Length in mm; `Too small` under 5 mm; empty when there is no root |
| `length_px`, `length_mm`, `length_cm` | Traced length |

Filter on `status == "OK"` before averaging: `Too small` rows still contain a
numeric length.

## Troubleshooting

- **`ERROR: No plate regions found`**: the scan has no bright region that looks
  like a plate. This stops the whole run, so move that file out of
  `step_1_input/` and run again.
- **A root start is in the wrong place**: press `s` and click the correct start.
- **The traced path takes the wrong route**: the trace uses only the start and
  tip, so crossing or touching roots can pull it onto a neighbor. Check both
  points. There are no intermediate waypoints; if the path still will not follow
  the root, mark the lane with `n` and measure that root another way.
