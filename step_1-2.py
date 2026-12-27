#!/usr/bin/env python3
"""
step_1-2.py — semi-automated root length measurement.

  1. Lane detection finds where each of the 8 roots STARTS.
  2. A window opens for each plate. For each root, left to right, you click the root's
     END (tip). The root is traced from its start to your click and the
     length is shown. ENTER confirms and moves to the next root.
  3. Results are saved to results/root_lengths.csv after every plate,
     with a traced overlay in results/overlays/.

Keys in the window:
  click   set the tip of the current root (click again to move it)
  ENTER   confirm this root → next root  (after the last root: save the plate)
  u       undo — clears the tip; press again to go back and redo the previous root
  n       no root in this lane
  s       set the start yourself (then click the top of the root)
  a       add a root before the current one, for a plate with more than 8
  ESC     skip this plate (not saved)
  q       quit (plates already confirmed stay saved)

Everything lives in this folder: put input images in step_1_input/.
Steps 1-2 split each image into plates in step_1_output_half/ (skipped
if that image's plates are already there).
Plates already in results/root_lengths.csv are skipped, so you can quit
and pick up where you left off.

Usage:
  python step_1-2.py               # measure every plate not measured yet
  python step_1-2.py my_image.jpg  # (re-)measure one specific image
"""

import sys
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import (
    remove_small_objects,
    remove_small_holes,
    skeletonize,
    binary_opening,
    binary_closing,
    disk,
)
from skimage.measure import label, regionprops
from skimage.graph import route_through_array
from skimage.segmentation import watershed
from skimage.feature import peak_local_max


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ORIGINAL_PPCM = 314
PX_PER_MM = 31.4

HERE            = Path(__file__).resolve().parent
INPUT_DIR       = str(HERE / "step_1_input")
OUTPUT_FULL_DIR = str(HERE / "step_1_output_full")
OUTPUT_HALF_DIR = str(HERE / "step_1_output_half")
RESULTS_DIR     = str(HERE / "results")
OVERLAY_DIR     = str(HERE / "results" / "overlays")
PADDING         = 10
SUPPORTED       = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

N_LANES = 8  # one row of 8 seedlings per plate

# Semi-automated tracing
DISPLAY_MAX_H     = 950   # window size (px) the plate is shrunk to fit
DISPLAY_MAX_W     = 1400
SNAP_RADIUS_PX    = 40    # a click snaps onto the root centerline within this
PATH_SAMPLE_STEP  = 10    # measure length over every Nth traced pixel
COST_ON_SKELETON  = 1.0   # tracing cost: root centerline
COST_ON_ROOT      = 3.0   #               root pixels
COST_OFF_ROOT     = 30.0  #               agar (passable, bridges small gaps)

LANE_COLORS = [
    (255, 0, 0),     (0, 255, 0),     (0, 128, 255),   (255, 0, 255),
    (255, 255, 0),   (0, 255, 255),   (255, 128, 0),   (128, 0, 255),
]


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def _put_text_with_outline(img, text, x, y, scale, thickness, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def annotate_ppcm(img: np.ndarray, ppcm: float) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    text = f"ppcm: {ppcm:.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = w - tw - 8
    y = h - baseline - 8
    _put_text_with_outline(out, text, x, y, scale, thickness)
    return out


# ---------------------------------------------------------------------------
# Step 1-2: Image processing utilities
# ---------------------------------------------------------------------------

def threshold_image(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def find_plate_contours(binary: np.ndarray, min_area_fraction: float = 0.01,
                         min_aspect: float = 0.0, max_aspect: float = float('inf')):
    """Find candidate plate contours.

    min_aspect/max_aspect: reject a contour whose bounding-box aspect ratio
    (w/h) falls outside this range before ranking by area, so a fused/split
    blob (e.g. two plates merged, or a stray bright sliver) isn't accepted
    as a plate just because it is large. Real plates are ~square (aspect
    near 1.0). Permissive (0, inf) by default.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    flood = closed.copy()
    h, w = flood.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 255)
    filled = closed | cv2.bitwise_not(flood)

    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_area = binary.shape[0] * binary.shape[1]
    min_area = total_area * min_area_fraction
    large = [c for c in contours if cv2.contourArea(c) > min_area]

    valid = []
    for c in large:
        _, _, cw, ch = cv2.boundingRect(c)
        aspect = cw / max(ch, 1)
        if min_aspect < aspect < max_aspect:
            valid.append(c)
        else:
            print(f"  Rejected contour: {cw}x{ch}px, aspect={aspect:.2f} "
                  f"(not in {min_aspect}-{max_aspect}) — not plate-shaped")

    valid.sort(key=cv2.contourArea, reverse=True)
    return valid[:2]


def bounding_box_with_padding(contour, img_shape, padding: int = PADDING):
    x, y, w, h = cv2.boundingRect(contour)
    ih, iw = img_shape[:2]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(iw, x + w + padding)
    y2 = min(ih, y + h + padding)
    return x1, y1, x2, y2


def crop_to_inner_tape_edge(img: np.ndarray, contour=None, bbox=None, max_inset_frac: float = 0.15):
    """Crop to the INSIDE of the white tape border instead of the outside.

    Sweeps inward from each edge to find where mean brightness drops from
    tape-level to plate-interior level.

    Safety net: before finalizing, checks whether any non-background,
    non-tape ("content" — agar/root/seedling) pixels sit in the strip
    about to be discarded. If so, pulls that edge back out to just past
    the content instead, so real root/seedling pixels never get cropped.

    Args:
        img:            full image (post Step 1 crop) the contour/bbox lives in
        contour:        the detected bright (tape) contour for one plate —
                         pass this OR bbox, not both
        bbox:           (x, y, w, h) to use directly instead of a contour —
                         needed for the bisect-fallback path, which has no
                         contour but still has a tape border to crop inside of
        max_inset_frac: cap on how far inward any edge may creep, as a
                         fraction of that side's length — guards against a
                         noisy brightness profile eroding too aggressively

    Returns (x1, y1, x2, y2) crop box.
    """
    if bbox is not None:
        x, y, w, h = bbox
    else:
        x, y, w, h = cv2.boundingRect(contour)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    region = gray[y:y+h, x:x+w]

    # Otsu on just this plate's own bbox gives an adaptive tape-vs-interior
    # brightness cutoff (tape ≈ white, agar/roots are notably dimmer).
    try:
        local_thresh = threshold_otsu(region)
    except Exception:
        local_thresh = region.mean()

    def sweep(profile, max_inset):
        """Return how many pixels inward before mean brightness first drops
        below local_thresh, capped at max_inset."""
        for i in range(max_inset):
            if profile[i] < local_thresh:
                return i
        return max_inset

    max_inset_x = int(w * max_inset_frac)
    max_inset_y = int(h * max_inset_frac)

    left_profile   = region.mean(axis=0)              # brightness per column, left→right
    right_profile  = region.mean(axis=0)[::-1]         # right→left
    top_profile    = region.mean(axis=1)              # brightness per row, top→bottom
    bottom_profile = region.mean(axis=1)[::-1]         # bottom→top

    inset_l = sweep(left_profile, max_inset_x)
    inset_r = sweep(right_profile, max_inset_x)
    inset_t = sweep(top_profile, max_inset_y)
    inset_b = sweep(bottom_profile, max_inset_y)

    cand_x1, cand_x2 = x + inset_l, x + w - inset_r
    cand_y1, cand_y2 = y + inset_t, y + h - inset_b

    # Safety check: don't crop into real content. "Content" = pixels that
    # are neither tape-bright nor background-black — i.e. agar/root/tissue
    # brightness, sitting inside the strip we're about to discard.
    bg_dark_thresh = max(20, int(local_thresh * 0.25))

    def strip_has_content(strip):
        if strip.size == 0:
            return False
        mid_tone = (strip > bg_dark_thresh) & (strip < local_thresh)
        return np.count_nonzero(mid_tone) > (0.02 * strip.size)  # >2% of strip

    if inset_l > 0 and strip_has_content(gray[y:y+h, x:x+inset_l]):
        cand_x1 = x  # pull back out — don't crop this side at all
    if inset_r > 0 and strip_has_content(gray[y:y+h, x+w-inset_r:x+w]):
        cand_x2 = x + w
    if inset_t > 0 and strip_has_content(gray[y:y+inset_t, x:x+w]):
        cand_y1 = y
    if inset_b > 0 and strip_has_content(gray[y+h-inset_b:y+h, x:x+w]):
        cand_y2 = y + h

    ih, iw = img.shape[:2]
    return (max(0, cand_x1), max(0, cand_y1),
            min(iw, cand_x2), min(ih, cand_y2))


# ---------------------------------------------------------------------------
# Step 1-2: Pipeline steps
# ---------------------------------------------------------------------------

def step1_crop_both_plates(img: np.ndarray, stem: str):
    print("\n[Step 1] Detecting plates and removing background...")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = threshold_image(gray)

    # Loose sanity band here (not the tight square check Step 2 uses) —
    # this union may legitimately span a whole plate or two stacked
    # plates, but a degenerate sliver (e.g. a label/edge artifact caught
    # by Otsu) should still be rejected rather than corrupting the crop.
    contours = find_plate_contours(binary, min_area_fraction=0.005,
                                    min_aspect=0.3, max_aspect=3.0)
    print(f"  Found {len(contours)} large region(s) after thresholding.")

    if len(contours) == 0:
        print("  ERROR: No plate regions found. Check that the image has bright plates on a dark background.")
        sys.exit(1)

    all_x, all_y, all_x2, all_y2 = [], [], [], []
    for c in contours:
        x1, y1, x2, y2 = bounding_box_with_padding(c, img.shape)
        all_x.append(x1); all_y.append(y1)
        all_x2.append(x2); all_y2.append(y2)
        print(f"  Region bbox: ({x1}, {y1}) -> ({x2}, {y2})")

    cx1, cy1 = min(all_x), min(all_y)
    cx2, cy2 = max(all_x2), max(all_y2)
    print(f"  Combined crop region: ({cx1}, {cy1}) -> ({cx2}, {cy2})")
    print(f"  Crop size: {cx2 - cx1} x {cy2 - cy1} px")

    cropped = img[cy1:cy2, cx1:cx2]
    ppcm = ORIGINAL_PPCM
    print(f"  Pixels/cm: {ppcm} (no resize applied)")

    os.makedirs(OUTPUT_FULL_DIR, exist_ok=True)
    intermediate_path = os.path.join(OUTPUT_FULL_DIR, f"{stem}_intermediate.png")
    cv2.imwrite(intermediate_path, cropped)
    print(f"  Saved intermediate: {intermediate_path}")

    return cropped, ppcm


def step2_split_plates(cropped: np.ndarray, ppcm: float, stem: str):
    print("\n[Step 2] Splitting into individual plates (cropping to inside of tape)...")
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    binary = threshold_image(gray)

    # Real plates are ~square (12x12cm) — reject anything far from that
    # aspect ratio rather than silently accepting a fused/split blob.
    contours = find_plate_contours(binary, min_area_fraction=0.01,
                                    min_aspect=0.6, max_aspect=1.6)
    print(f"  Found {len(contours)} plate-shaped contour(s).")

    if len(contours) < 2:
        print("  WARNING: Fewer than 2 plates detected. Falling back to horizontal bisect.")
        h, w = cropped.shape[:2]
        mid = h // 2
        plate_pairs = []
        for pos, (by1, by2) in zip(["top", "bottom"], [(0, mid), (mid, h)]):
            # Bisecting alone still includes the tape/rim border on the
            # left/right edges — apply the same inside-the-tape crop here
            # too, not just on the contour-found path, or the rim ends up
            # inside the edge lanes and gets mistaken for root texture.
            x1, y1, x2, y2 = crop_to_inner_tape_edge(cropped, bbox=(0, by1, w, by2 - by1))
            print(f"  plate_{pos} bbox (bisect, inside tape): ({x1}, {y1}) -> ({x2}, {y2}), size: {x2-x1} x {y2-y1} px")
            plate_pairs.append((pos, cropped[y1:y2, x1:x2]))
    else:
        contours.sort(key=lambda c: cv2.boundingRect(c)[1])
        plate_pairs = []
        for pos, contour in zip(["top", "bottom"], contours):
            x1, y1, x2, y2 = crop_to_inner_tape_edge(cropped, contour)
            print(f"  plate_{pos} bbox (inside tape): ({x1}, {y1}) -> ({x2}, {y2}), size: {x2-x1} x {y2-y1} px")
            plate_pairs.append((pos, cropped[y1:y2, x1:x2]))

    os.makedirs(OUTPUT_HALF_DIR, exist_ok=True)
    for pos, plate_img in plate_pairs:
        annotated = annotate_ppcm(plate_img, ppcm)
        out_path = os.path.join(OUTPUT_HALF_DIR, f"{stem}_plate_{pos}.png")
        cv2.imwrite(out_path, annotated)
        print(f"  Saved: {out_path}  ({annotated.shape[1]}x{annotated.shape[0]} px, ppcm={ppcm:.1f})")

    return plate_pairs


# ---------------------------------------------------------------------------
# Root measurement helpers
# ---------------------------------------------------------------------------

def crop_for_plate(img, fn):
    h, w = img.shape[:2]
    y1, y2 = int(0.08 * h), int(0.92 * h)
    x1, x2 = int(0.079 * w), int(0.94 * w)
    return img[y1:y2, x1:x2], (y1, x1)


def segment_roots(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    vals = blur[blur > 0]
    thr = threshold_otsu(vals) if len(vals) else threshold_otsu(blur)
    mask = blur > thr
    mask = binary_closing(mask, disk(2))
    mask = binary_opening(mask, disk(1))
    mask = remove_small_objects(mask, min_size=150)
    mask = remove_small_holes(mask, area_threshold=150)
    return mask


def make_lanes(width: int, n: int = N_LANES, pad: int = 70):
    edges = np.linspace(0, width, n + 1).astype(int)
    lanes = []
    for i in range(n):
        x1 = max(0, edges[i] - pad)
        x2 = min(width, edges[i + 1] + pad)
        lanes.append((x1, x2))
    return lanes, edges


def split_touching_objects(binary: np.ndarray) -> np.ndarray:
    binary = binary.astype(bool)
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=10, threshold_abs=2, labels=binary)
    markers = np.zeros_like(binary, dtype=int)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    if markers.max() == 0:
        return label(binary)
    markers = ndi.label(markers > 0)[0]
    return watershed(-distance, markers, mask=binary)


def root_component_score(r, lane_h):
    minr, minc, maxr, maxc = r.bbox
    h = maxr - minr
    w = maxc - minc
    return (h * 4.0) - (w * 2.5) + (r.area * 0.01) - (minr * 1.5)


def is_valid_root_candidate(r, lane_h):
    minr, minc, maxr, maxc = r.bbox
    h = maxr - minr
    w = maxc - minc
    if minr > lane_h * 0.35:
        return False
    if h < lane_h * 0.18:
        return False
    if w > lane_h * 0.45:
        return False
    # No real root spans the entire plate height — there's always margin
    # at the top (collet) and bottom (plate rim) it can't occupy. A
    # candidate this tall is a plate-edge/rim artifact, not a root, and
    # would otherwise win on score alone (height dominates the formula).
    if h > lane_h * 0.85:
        return False
    return True


def pick_root_component(comps, lane_h):
    valid = [r for r in comps if is_valid_root_candidate(r, lane_h)]
    if not valid:
        return None
    return max(valid, key=lambda r: root_component_score(r, lane_h))




# ---------------------------------------------------------------------------
# Semi-automated: auto-detect where each root STARTS, user clicks the TIP
# ---------------------------------------------------------------------------

def detect_lane_starts(plate_img: np.ndarray):
    """Lane detection (candidate gathering + double/empty lane
    reconciliation) to find the TOP of each lane's root.

    Returns (starts, edges, mask), all in full-plate coordinates:
      starts[i]  (x, y) of the top of lane i's root, or None if no root found
      edges      lane boundary x positions (N_LANES + 1 values)
      mask       full-plate boolean root mask
    """
    crop, (oy, ox) = crop_for_plate(plate_img, None)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = segment_roots(gray)
    h, w = mask.shape
    lanes, edges = make_lanes(w, n=N_LANES, pad=70)

    # Pass 1: gather ALL valid candidates per lane.
    lane_valid_candidates = []
    lane_h_list = []
    for (x1, x2) in lanes:
        lane_mask = np.zeros_like(mask, dtype=bool)
        lane_mask[:, x1:x2] = True
        lane = mask & lane_mask
        lane = binary_closing(lane, disk(2))
        lane = binary_opening(lane, disk(1))
        lane = remove_small_objects(lane, min_size=150)
        lane = remove_small_holes(lane, area_threshold=150)

        lab_lane = label(lane)
        comps = [r for r in regionprops(lab_lane) if r.area >= 200]

        if len(comps) == 1 and comps[0].area > 3000:
            split_lab = split_touching_objects(lane)
            lab_lane = split_lab
            comps = [r for r in regionprops(lab_lane) if r.area >= 200]

        lane_h_list.append(lane.shape[0])
        valid = [r for r in comps if is_valid_root_candidate(r, lane.shape[0])]
        lane_valid_candidates.append(valid)

    # Pass 2: reassign the extra root from a double lane to the nearest
    # empty lane (a root that drifted sideways out of its own lane).
    empty_idxs = [i for i, c in enumerate(lane_valid_candidates) if len(c) == 0]
    double_idxs = [i for i, c in enumerate(lane_valid_candidates) if len(c) >= 2]

    for d in double_idxs:
        if not empty_idxs:
            break
        candidates = sorted(lane_valid_candidates[d],
                             key=lambda r: root_component_score(r, lane_h_list[d]),
                             reverse=True)
        keep, extra = candidates[0], candidates[1]
        extra_x_global = extra.centroid[1]
        lane_centers = [(x1 + x2) / 2 for (x1, x2) in lanes]
        nearest_empty = min(empty_idxs, key=lambda e: abs(lane_centers[e] - extra_x_global))
        lane_valid_candidates[nearest_empty] = [extra]
        lane_valid_candidates[d] = [keep]
        empty_idxs.remove(nearest_empty)

    starts = []
    for i in range(N_LANES):
        valid = lane_valid_candidates[i]
        if not valid:
            starts.append(None)
            continue
        r = max(valid, key=lambda rr: root_component_score(rr, lane_h_list[i]))
        top = r.coords[:, 0].min()
        top_xs = r.coords[r.coords[:, 0] == top, 1]
        starts.append((int(np.median(top_xs)) + ox, int(top) + oy))

    full_mask = np.zeros(plate_img.shape[:2], dtype=bool)
    full_mask[oy:oy + h, ox:ox + w] = mask
    edges_full = [int(e) + ox for e in edges]
    return starts, edges_full, full_mask


def build_cost_map(mask: np.ndarray):
    """Cost image for tracing: cheapest along the root centerline, a bit more
    on root pixels, expensive on agar (still passable, so small gaps in the
    mask don't break the trace)."""
    skel = skeletonize(mask)
    cost = np.full(mask.shape, COST_OFF_ROOT, dtype=np.float32)
    cost[mask] = COST_ON_ROOT
    cost[skel] = COST_ON_SKELETON
    return cost, skel


def snap_to_skeleton(skel: np.ndarray, x: int, y: int, r: int = SNAP_RADIUS_PX):
    """Move a click onto the nearest root centerline pixel within r px."""
    h, w = skel.shape
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    ys, xs = np.nonzero(skel[y0:y1, x0:x1])
    if len(ys) == 0:
        return x, y
    d2 = (ys + y0 - y) ** 2 + (xs + x0 - x) ** 2
    k = int(np.argmin(d2))
    if d2[k] > r * r:
        return x, y
    return int(xs[k] + x0), int(ys[k] + y0)


def trace_root(cost: np.ndarray, start, tip, margin: int = 300):
    """Least-cost path from start to tip along the root. Returns
    (path as Nx2 array of (y, x), length in px).

    Length is measured over points sampled every PATH_SAMPLE_STEP pixels
    instead of summing every 1 / √2 pixel step — the pixel staircase
    overestimates the length of a smooth curve."""
    (sx, sy), (tx, ty) = start, tip
    h, w = cost.shape
    x0, x1 = max(0, min(sx, tx) - margin), min(w, max(sx, tx) + margin + 1)
    y0, y1 = max(0, min(sy, ty) - margin), min(h, max(sy, ty) + margin + 1)
    window = cost[y0:y1, x0:x1].astype(np.float64)
    path, _ = route_through_array(window, (sy - y0, sx - x0), (ty - y0, tx - x0),
                                  fully_connected=True, geometric=True)
    path = np.array(path) + [y0, x0]
    sampled = path[::PATH_SAMPLE_STEP]
    if len(path) > 1 and not np.array_equal(sampled[-1], path[-1]):
        sampled = np.vstack([sampled, path[-1]])
    length_px = float(np.sqrt((np.diff(sampled, axis=0) ** 2).sum(axis=1)).sum())
    return path, length_px


class QuitRequested(Exception):
    pass


class TipClicker:
    """One window per plate. Walks through the roots left to right; for each, the user
    clicks the root's tip, sees the traced length, and presses ENTER.

    Keys:  ENTER confirm   u undo   n no root   s set start   a add root
           ESC skip plate   q quit
    """

    def __init__(self, plate_img, starts, edges, cost, skel, title):
        self.plate_img = plate_img
        self.cost = cost
        self.skel = skel
        self.title = title
        h, w = plate_img.shape[:2]
        self.h, self.w = h, w
        self.scale = min(DISPLAY_MAX_H / h, DISPLAY_MAX_W / w, 1.0)
        self.base = cv2.resize(plate_img, None, fx=self.scale, fy=self.scale,
                               interpolation=cv2.INTER_AREA)
        self.roots = [self._new_root(starts[i], (edges[i] + edges[i + 1]) / 2)
                      for i in range(N_LANES)]
        self.cur = 0
        self.setting_start = False
        self.dirty = True

    @staticmethod
    def _new_root(start=None, lane_x=None):
        """lane_x is where the "none" label goes; None marks a root added with 'a'."""
        return {"start": start, "tip": None, "path": None,
                "length_px": None, "status": None, "lane_x": lane_x}

    # --- coordinate helpers --------------------------------------------------
    def _d(self, x, y):
        return int(x * self.scale), int(y * self.scale)

    # --- mouse ---------------------------------------------------------------
    def mouse_callback(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.cur >= len(self.roots):
            return
        ox = min(max(int(x / self.scale), 0), self.w - 1)
        oy = min(max(int(y / self.scale), 0), self.h - 1)
        root = self.roots[self.cur]

        if self.setting_start or root["start"] is None:
            root["start"] = (ox, oy)
            root["tip"] = root["path"] = root["length_px"] = None
            self.setting_start = False
        else:
            tip = snap_to_skeleton(self.skel, ox, oy)
            path, length_px = trace_root(self.cost, root["start"], tip)
            root["tip"], root["path"], root["length_px"] = tip, path, length_px
        self.dirty = True

    # --- drawing -------------------------------------------------------------
    def _draw_path(self, viz, path, color, thickness):
        pts = (path[:, ::-1] * self.scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(viz, [pts], False, color, thickness, cv2.LINE_AA)

    def render(self):
        viz = self.base.copy()

        for i, root in enumerate(self.roots):
            color = LANE_COLORS[i % len(LANE_COLORS)]
            is_cur = (i == self.cur)

            if root["start"] is not None:
                sx, sy = self._d(*root["start"])
                cv2.circle(viz, (sx, sy), 7 if is_cur else 4, color, -1)
                if is_cur:
                    cv2.circle(viz, (sx, sy), 10, (255, 255, 255), 2)

            if root["path"] is not None and (root["status"] == "OK" or is_cur):
                path_color = (0, 255, 255) if is_cur else color
                self._draw_path(viz, root["path"], path_color, 3 if is_cur else 2)
                tx, ty = self._d(*root["tip"])
                cv2.circle(viz, (tx, ty), 6, path_color, 2)
            elif root["status"] == "No root":
                x = root["start"][0] if root["start"] else root["lane_x"]
                if x is not None:
                    _put_text_with_outline(viz, f"R{i+1} none", int(x * self.scale) - 30, 60, 0.5, 1)

        self._draw_banner(viz)
        return viz

    def _draw_banner(self, viz):
        total = len(self.roots)
        if self.cur >= total:
            head = f"ALL {total} DONE"
            msg = f"ENTER = save plate    u = redo root {total}    a = add a root"
        else:
            n = self.cur + 1
            root = self.roots[self.cur]
            head = f"ROOT {n} / {total}"
            if self.setting_start or root["start"] is None:
                msg = f"Click the TOP (start) of root {n}   (n = no root)"
            elif root["tip"] is None:
                msg = f"Click the END (tip) of root {n}"
            else:
                mm = root["length_px"] / PX_PER_MM
                msg = f"Root {n} = {mm:.1f} mm   ENTER = confirm   u = undo   (click again to move tip)"
        keys = "ENTER confirm | u undo | n no root | s set start | a add root"
        keys2 = "ESC skip plate | q quit"

        # bottom-left corner, clear of the rosettes along the top
        top = viz.shape[0] - 125
        cv2.rectangle(viz, (5, top), (620, top + 120), (0, 0, 0), -1)
        cv2.rectangle(viz, (5, top), (620, top + 120), (0, 255, 255), 2)
        for text, dy, scale, color, thick in [
                (head, 35, 1.0, (0, 255, 255), 2),
                (msg, 60, 0.45, (255, 255, 255), 1),
                (keys, 80, 0.4, (180, 180, 180), 1),
                (keys2, 96, 0.4, (180, 180, 180), 1),
                (self.title, 112, 0.35, (180, 180, 180), 1)]:
            cv2.putText(viz, text, (15, top + dy), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, thick, cv2.LINE_AA)

    # --- keys ----------------------------------------------------------------
    def _undo(self):
        if self.cur < len(self.roots):
            root = self.roots[self.cur]
            if self.setting_start:
                self.setting_start = False
                return
            if root["tip"] is not None:
                root["tip"] = root["path"] = root["length_px"] = None
                return
            if root["lane_x"] is None:  # take back a root added with 'a'
                del self.roots[self.cur]
                return
        if self.cur > 0:
            self.cur -= 1
            root = self.roots[self.cur]
            root["tip"] = root["path"] = root["length_px"] = root["status"] = None
            print(f"    ↶ Redo root {self.cur + 1}")

    def run(self):
        """Returns the roots list if the plate was confirmed, None if skipped.
        Raises QuitRequested on q / window closed."""
        win = "Click root tips"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, self.base.shape[1], self.base.shape[0])
        cv2.setMouseCallback(win, self.mouse_callback)

        while True:
            if self.dirty:
                cv2.imshow(win, self.render())
                self.dirty = False
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    raise QuitRequested()
                continue
            self.dirty = True

            if key in (13, 10):  # ENTER
                if self.cur >= len(self.roots):
                    cv2.destroyWindow(win)
                    return self.roots
                root = self.roots[self.cur]
                if root["tip"] is None:
                    print(f"    Click the tip of root {self.cur + 1} first (or n = no root).")
                    continue
                root["status"] = "OK"
                print(f"    ✓ Root {self.cur + 1}: {root['length_px'] / PX_PER_MM:.2f} mm")
                self.cur += 1
            elif key == ord('u'):
                self._undo()
            elif key == ord('n') and self.cur < len(self.roots):
                root = self.roots[self.cur]
                root["tip"] = root["path"] = root["length_px"] = None
                root["status"] = "No root"
                self.setting_start = False
                print(f"    – Root {self.cur + 1}: no root")
                self.cur += 1
            elif key == ord('s') and self.cur < len(self.roots):
                self.setting_start = True
            elif key == ord('a'):
                self.roots.insert(self.cur, self._new_root())
                self.setting_start = False
                print(f"    + Added a root as root {self.cur + 1} ({len(self.roots)} total)")
            elif key == 27:  # ESC
                cv2.destroyWindow(win)
                return None
            elif key == ord('q'):
                cv2.destroyAllWindows()
                raise QuitRequested()


# ---------------------------------------------------------------------------
# Root measurement: one plate image (1 row), interactive
# ---------------------------------------------------------------------------

def plate_label(img_path) -> str:
    lbl = Path(img_path).stem
    for old, new in [("_plate_top", "-A"), ("_plate_bottom", "-B")]:
        lbl = lbl.replace(old, new)
    return lbl


def measure_plate_interactive(img_path) -> list[dict] | None:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  WARNING: Could not read {img_path}, skipping.")
        return None

    label_name = plate_label(img_path)
    print(f"\n  Plate: {label_name}  — detecting root starts...")
    starts, edges, mask = detect_lane_starts(img)
    cost, skel = build_cost_map(mask)
    found = sum(s is not None for s in starts)
    print(f"  Auto-found a root start in {found}/{N_LANES} lanes. Opening window...")

    roots = TipClicker(img, starts, edges, cost, skel, label_name).run()
    if roots is None:
        print("  ✗ Plate skipped (not saved).")
        return None

    rows = []
    overlay = img.copy()
    for i, root in enumerate(roots):
        row = {"source_image": label_name, "lane_id": i + 1,
               "start_x": None, "start_y": None, "tip_x": None, "tip_y": None}
        if root["status"] != "OK":
            row.update(status="No measurable root", measurement="No measurable root",
                       length_px=np.nan, length_mm=np.nan, length_cm=np.nan)
            rows.append(row)
            continue

        length_px = root["length_px"]
        length_mm = length_px / PX_PER_MM
        length_cm = length_px / ORIGINAL_PPCM
        status = "OK" if length_mm >= 5 else "Too small"
        row.update(status=status,
                   measurement=round(length_mm, 2) if status == "OK" else "Too small",
                   length_px=round(length_px, 2), length_mm=round(length_mm, 2),
                   length_cm=round(length_cm, 2),
                   start_x=root["start"][0], start_y=root["start"][1],
                   tip_x=root["tip"][0], tip_y=root["tip"][1])
        rows.append(row)

        color = LANE_COLORS[i % len(LANE_COLORS)]
        pts = root["path"][:, ::-1].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], False, color, 5, cv2.LINE_AA)
        cv2.circle(overlay, root["tip"], 14, color, 3)
        cv2.putText(overlay, f"R{i+1} {length_mm:.1f}mm",
                    (root["tip"][0] + 18, root["tip"][1] + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3, cv2.LINE_AA)

    os.makedirs(OVERLAY_DIR, exist_ok=True)
    overlay_path = os.path.join(OVERLAY_DIR, f"{Path(img_path).stem}_overlay.jpg")
    cv2.imwrite(overlay_path, overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  ✓ Plate saved. Overlay → {overlay_path}")
    return rows


# ---------------------------------------------------------------------------
# Full pipeline entry point
# ---------------------------------------------------------------------------

def get_plate_paths(src_path: str) -> list[Path]:
    """Use this image's split plates if they exist; otherwise run Steps 1-2."""
    stem = os.path.splitext(os.path.basename(src_path))[0]
    paths = []
    for pos in ("top", "bottom"):
        p = Path(OUTPUT_HALF_DIR) / f"{stem}_plate_{pos}.png"
        if p.is_file():
            paths.append(p)
    if len(paths) == 2:
        return paths

    print(f"\n{'='*60}")
    print(f"No split plates found for {stem} — running Steps 1-2.")
    img = cv2.imread(src_path)
    if img is None:
        print("  ERROR: Could not read image. Skipping.")
        return []
    cropped, ppcm = step1_crop_both_plates(img, stem)
    step2_split_plates(cropped, ppcm, stem)
    return [Path(OUTPUT_HALF_DIR) / f"{stem}_plate_{pos}.png" for pos in ("top", "bottom")]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "root_lengths.csv")
    df = pd.read_csv(csv_path) if os.path.isfile(csv_path) else pd.DataFrame()

    if len(sys.argv) >= 2:
        arg = sys.argv[1]
        src_path = arg if (os.path.isabs(arg) or os.path.isfile(arg)) else os.path.join(INPUT_DIR, arg)
        if not os.path.isfile(src_path):
            print(f"ERROR: File not found: {src_path}")
            sys.exit(1)
        files = [src_path]
        redo = True   # naming one image re-measures it even if already saved
    else:
        if not os.path.isdir(INPUT_DIR):
            print(f"ERROR: Input folder '{INPUT_DIR}/' not found.")
            sys.exit(1)
        files = [os.path.join(INPUT_DIR, f) for f in sorted(os.listdir(INPUT_DIR))
                 if os.path.splitext(f)[1].lower() in SUPPORTED]
        if not files:
            print(f"No supported images found in '{INPUT_DIR}/'.")
            sys.exit(1)
        print(f"Found {len(files)} image(s) in '{INPUT_DIR}/'.")
        redo = False

    done = set(df["source_image"]) if not df.empty else set()
    try:
        for src_path in files:
            for plate_path in get_plate_paths(src_path):
                lbl = plate_label(plate_path)
                if lbl in done and not redo:
                    print(f"  {lbl}: already measured — skipping "
                          f"(run with that image's filename to redo it).")
                    continue
                rows = measure_plate_interactive(plate_path)
                if rows is None:
                    continue
                if not df.empty:
                    df = df[df["source_image"] != lbl]
                df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
                df.to_csv(csv_path, index=False)   # save after every plate
                done.add(lbl)
    except QuitRequested:
        print("\nQuit — plates already confirmed are saved; the open plate was not.")

    if df.empty:
        print("\nNo measurements saved.")
        return

    ok = df[df["status"] == "OK"]
    print(f"\nCSV → {csv_path}")
    print(f"Plates measured       : {df['source_image'].nunique()}")
    print(f"Roots measured (OK)   : {len(ok)}")
    if not ok.empty:
        print(f"Mean root length (mm) : {ok['length_mm'].mean():.2f}")
        print(f"Max root length (mm)  : {ok['length_mm'].max():.2f}")


if __name__ == "__main__":
    main()
