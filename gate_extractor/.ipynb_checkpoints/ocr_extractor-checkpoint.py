"""
OCR-based Gate Extractor Module.
Direct copy from Gate_extraction_stage2 (1).ipynb
"""

# Imports (same as notebook cell 2)
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import gc

import cv2
import numpy as np
import math


def test_single_image(image_path: str, debug_cx: bool = True, debug_symbols: bool = False):
    """
    Test gate extraction on a single image with debug output.
    
    Usage in notebook:
        from gate_extractor.ocr_extractor import test_single_image
        test_single_image("outputs/images_30/2407.06684_p4_fig6.png", debug_cx=True)
    
    Args:
        image_path: Path to image file
        debug_cx: Show CX detection details
        debug_symbols: Show detected symbols (dots, targets, crosses, etc.)
    """
    print(f"Testing: {image_path}")
    print("=" * 60)
    
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"ERROR: Cannot read image")
        return
    
    print(f"Image shape: {img.shape}")
    
    # Test CX detection with debug
    if debug_cx:
        print("\n--- CX Symbol Detection (Old Method) ---")
        cx_pairs = detect_cx_from_symbols_v4(img)
        print(f"CX pairs found: {len(cx_pairs)}")
        for p in cx_pairs:
            print(f"  {p}")
    
    # Test full extraction
    print("\n--- Full Gate Extraction ---")
    extractor = GateExtractor(conf_thr=0.55)
    result = extractor.extract(image_path)
    
    print(f"Gates: {result['gate_list']}")
    print(f"Counts: {result['gate_counts']}")
    print(f"OCR tokens: {len(result['ocr_tokens'])}")
    
    # Show symbol detection details (always show if no CX found, or if debug_symbols=True)
    has_cx = "cx" in result['gate_list'] or "cnot" in result['gate_list']
    if debug_symbols or (not has_cx and 'symbol_debug' in result):
        print("\n--- Symbol Detection Details ---")
        debug_info = result.get('symbol_debug', {})
        print(f"Wires detected: {debug_info.get('wires', 0)}")
        print(f"Control dots: {debug_info.get('dots', 0)}")
        print(f"Targets (⊕): {debug_info.get('targets', 0)}")
        print(f"Crosses (×): {debug_info.get('crosses', 0)}")
        print(f"Vertical lines: {debug_info.get('vlines', 0)}")
        print(f"Swap pairs: {debug_info.get('swap_pairs', 0)}")
        print(f"Control links found: {debug_info.get('control_links', 0)}")
        
        # If we have the details, show why linking might have failed
        if not has_cx:
            print("\n⚠️  No CNOT gates detected. Possible reasons:")
            if debug_info.get('dots', 0) == 0:
                print("  - No control dots detected (solid black circles)")
            if debug_info.get('targets', 0) == 0:
                print("  - No target symbols (⊕) detected")
            if debug_info.get('dots', 0) > 0 and debug_info.get('targets', 0) > 0:
                print("  - Dots and targets found but not linked (check x-alignment/vertical connections)")
            if debug_info.get('wires', 0) < 2:
                print("  - Less than 2 wires detected (need multiple qubits for CNOT)")
        
        # Note: Measurement operations are not included as gates
        # (measurement is an operation, not a quantum gate)
    
    return result


# Symbol detection functions (same as notebook cell 3)
def _binarize_for_symbols(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 7
    )
    bw = cv2.medianBlur(bw, 3)
    return bw, gray

# ----------------------------
# wire detection
# ----------------------------
def _detect_wire_ys(bw, min_frac=0.35, cluster_tol=8):
    """
    Return sorted wire y-centers by extracting long horizontal strokes.
    bw must be binary with ink=255, background=0 (THRESH_BINARY_INV style).
    """
    h, w = bw.shape[:2]

    # keep mostly-horizontal strokes - more lenient kernel
    k = max(20, w // 20)  # adaptive horizontal kernel width (more lenient)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)

    cnts, _ = cv2.findContours(horiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ys = []
    for c in cnts:
        x, y, ww, hh = cv2.boundingRect(c)
        # More lenient: wires need to be at least 35% of width (was 55%)
        if ww < int(min_frac * w):
            continue
        # Wires are thin - allow slightly thicker (was 12, now 15)
        if hh > 15:
            continue
        ys.append(y + hh / 2.0)

    if not ys:
        return []

    ys = sorted(ys)

    # cluster y values into distinct wire rows
    clusters = []
    cur = [ys[0]]
    for v in ys[1:]:
        if abs(v - cur[-1]) <= cluster_tol:
            cur.append(v)
        else:
            clusters.append(float(np.mean(cur)))
            cur = [v]
    clusters.append(float(np.mean(cur)))

    return sorted(clusters)


def _snap_y_to_wires(y, wire_ys, y_tol=8):
    if not wire_ys:
        return None
    wire_ys = np.asarray(wire_ys, dtype=np.float32)
    j = int(np.argmin(np.abs(wire_ys - y)))
    if abs(float(wire_ys[j]) - float(y)) <= y_tol:
        return float(wire_ys[j])
    return None

def _vertical_mask(bw):
    h = bw.shape[0]
    k = max(9, h // 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    return vert

def _hough_circles(gray):
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(
        g, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=8,  # Very reduced minDist to find closer circles
        param1=60, param2=12,  # More lenient parameters (lower thresholds)
        minRadius=2, maxRadius=20  # Wider radius range
    )
    if circles is None:
        return []
    return np.round(circles[0]).astype(int).tolist()  # [(x,y,r),...]

def _circle_vertical_symmetry(bw, cx, cy, r):
    h, w = bw.shape
    cx, cy, r = int(cx), int(cy), int(r)
    x0, x1 = max(0, cx-1), min(w-1, cx+1)

    top = bw[max(0, cy-r):cy, x0:x1+1]
    bot = bw[cy+1:min(h, cy+r+1), x0:x1+1]
    top_r = float((top > 0).mean()) if top.size else 0.0
    bot_r = float((bot > 0).mean()) if bot.size else 0.0
    return top_r, bot_r, min(top_r, bot_r)

# ----------------------------
# CX detection WITH wire snap (NEW)
# ----------------------------
def detect_cx_from_symbols_v4(img_bgr, x_tol=10, dy_max=350, y_tol=10):
    bw, gray = _binarize_for_symbols(img_bgr)

    # wires (use your existing one)
    wire_ys = _detect_wire_ys(bw)
    vert = _vertical_mask(bw)

    # controls = FILLED DOTS (your filtered dot detector)
    # Note: detect_cx_from_symbols_v4 doesn't use wire filtering for dots (for compatibility)
    dots = _find_control_dots(bw, gray=gray)

    # targets = circles (Hough)
    circles = _hough_circles(gray)  # returns [(x,y,r),...]

    if not wire_ys or not dots or not circles:
        return []

    # snap helpers
    def snap_y(y):
        return _snap_y_to_wires(y, wire_ys, y_tol=y_tol)

    # keep only circles that lie on a wire row
    circ_on_wire = []
    for (cx, cy, r) in circles:
        ys = snap_y(cy)
        if ys is None:
            continue
        circ_on_wire.append((float(cx), float(ys), float(r)))

    # keep only dots that lie on a wire row, and ignore left-margin punctuation
    h, w = bw.shape[:2]
    x_min = 0.08 * w  # drop ":" / labels area
    dot_on_wire = []
    for (dx, dy, db) in dots:
        if dx < x_min:
            continue
        ys = snap_y(dy)
        if ys is None:
            continue
        dot_on_wire.append((float(dx), float(ys), db))

    cx_pairs = []

    # For each DOT control, find nearest CIRCLE (target) on same x-column
    for (dx, dy, db) in dot_on_wire:
        best = None
        best_d = 1e9

        for (tx, ty, tr) in circ_on_wire:
            if abs(tx - dx) > x_tol:
                continue
            d = abs(ty - dy)
            if d < 2:         # same wire = not a CX pair
                continue
            if d > dy_max:
                continue
            if d < best_d:
                best_d = d
                best = (tx, ty)

        if best is None:
            continue

        tx, ty = best
        y0, y1 = sorted([dy, ty])
        x = int(round(dx))
        strip = vert[int(y0):int(y1)+1, max(0, x-1):min(vert.shape[1], x+2)]
        if strip.size == 0:
            continue
        if float((strip > 0).mean()) < 0.05:
            continue

        cx_pairs.append({
            "type": "cx",
            "control_center": (dx, dy),
            "target_center": (tx, ty),
        })

    return cx_pairs


def _find_control_dots(bw, gray=None, wire_ys=None):
    """
    Find control dots using two methods:
    1. Connected components (filled circles)
    2. HoughCircles (as fallback if method 1 finds too few)
    """
    dots = []
    
    # Method 1: Connected components for filled circles
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in cnts:
        area = cv2.contourArea(c)
        # More lenient size range - allow smaller dots
        if area < 5 or area > 800:  # Lowered min from 8 to 5, increased max from 600 to 800
            continue

        x, y, w, h = cv2.boundingRect(c)
        if w < 2 or h < 2:
            continue

        ar = w / float(h)
        # More lenient aspect ratio - allow slightly elongated shapes
        if ar < 0.4 or ar > 1.8:  # More lenient (was 0.5-1.6)
            continue

        peri = cv2.arcLength(c, True)
        if peri <= 1e-6:
            continue

        # circularity: 1.0 = perfect circle (more lenient)
        circ = 4.0 * math.pi * area / (peri * peri)
        if circ < 0.35:  # Even more lenient (was 0.40)
            continue

        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = area / float(hull_area + 1e-6)
        if solidity < 0.60:  # Even more lenient (was 0.65)
            continue

        cx = x + w / 2.0
        cy = y + h / 2.0
        
        # Check if it's filled (control dots are solid)
        # Sample center region - use larger region for more reliable check
        x0, y0 = max(0, int(cx - w/3)), max(0, int(cy - h/3))
        x1, y1 = min(bw.shape[1], int(cx + w/3)), min(bw.shape[0], int(cy + h/3))
        center_roi = bw[y0:y1, x0:x1]
        if center_roi.size > 0:
            fill_ratio = (center_roi > 0).mean()
            if fill_ratio < 0.45:  # Even more lenient - should be at least 45% filled
                continue

        dots.append((cx, cy, (x, y, x + w, y + h)))
    
    # Method 2: HoughCircles fallback (ALWAYS try if we have gray image, regardless of dot count)
    # This helps when connected components miss small dots
    # Always run HoughCircles to catch dots that connected components missed
    if gray is not None:
        circles = _hough_circles(gray)
        # Track which circles we've already added (to avoid duplicates with method 1)
        existing_centers = [(dx, dy) for (dx, dy, _) in dots]
        for (cx, cy, r) in circles:
            # Filter by size (dots are small) - more lenient
            if r < 2 or r > 18:  # Slightly wider range
                continue
            
            # Skip if too close to an existing dot (avoid duplicates)
            is_duplicate = False
            for (ex, ey) in existing_centers:
                if np.sqrt((cx - ex)**2 + (cy - ey)**2) < 12.0:  # Slightly larger duplicate threshold
                    is_duplicate = True
                    break
            if is_duplicate:
                continue
            
            # Check if filled (sample center) - more lenient
            x0, y0 = max(0, int(cx - r//2)), max(0, int(cy - r//2))
            x1, y1 = min(bw.shape[1], int(cx + r//2)), min(bw.shape[0], int(cy + r//2))
            if x1 > x0 and y1 > y0:
                center_roi = bw[y0:y1, x0:x1]
                if center_roi.size > 0:
                    fill_ratio = (center_roi > 0).mean()
                    if fill_ratio > 0.40:  # Even more lenient - at least 40% filled
                        # Check if near wire (if wires detected) - but be very lenient
                        if wire_ys and len(wire_ys) > 0:
                            wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
                            j = int(np.argmin(np.abs(wire_ys_arr - cy)))
                            if abs(float(wire_ys_arr[j]) - float(cy)) <= 35.0:  # Very lenient wire snapping (35px)
                                dots.append((float(cx), float(cy), (int(cx-r), int(cy-r), int(cx+r), int(cy+r))))
                        else:
                            # If no wires detected, still add the dot (might be a valid control dot)
                            dots.append((float(cx), float(cy), (int(cx-r), int(cy-r), int(cx+r), int(cy+r))))
    
    # Deduplicate dots that might have been found by both methods
    if len(dots) > 1:
        dedup_dots = []
        for dx, dy, db in dots:
            is_duplicate = False
            for edx, edy, edb in dedup_dots:
                # If centers are within 10 pixels, consider duplicate
                dist = np.sqrt((dx - edx)**2 + (dy - edy)**2)
                if dist < 10.0:
                    is_duplicate = True
                    break
            if not is_duplicate:
                dedup_dots.append((dx, dy, db))
        dots = dedup_dots

    return dots


def _find_cx_targets(bw, wire_ys=None):
    """
    Find ⊕ targets:
    - detect circles (Hough)
    - verify a plus sign inside near center
    - filter by size and position
    """
    h, w = bw.shape[:2]
    
    # Hough works better on edges
    edges = cv2.Canny(bw, 50, 150)

    circles = cv2.HoughCircles(
        edges,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=10,
        param1=120,
        param2=10,
        minRadius=4,   # smaller
        maxRadius=50   # a bit larger
    )

    targets = []
    if circles is None:
        return targets

    circles = np.round(circles[0]).astype(int)
    for (x, y, r) in circles:
        # Filter by size: targets are typically medium-sized (not tiny, not huge)
        if r < 5 or r > 25:
            continue
        
        # Filter: if wires detected, target should be near a wire
        if wire_ys and len(wire_ys) > 0:
            wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
            j = int(np.argmin(np.abs(wire_ys_arr - y)))
            if abs(float(wire_ys_arr[j]) - float(y)) > 15.0:  # Too far from any wire
                continue
        
        # check for a plus inside: vertical + horizontal strokes through center
        r2 = max(3, int(r * 0.55))
        x0, x1 = max(0, x-r2), min(bw.shape[1]-1, x+r2)
        y0, y1 = max(0, y-r2), min(bw.shape[0]-1, y+r2)

        roi = bw[y0:y1+1, x0:x1+1]
        if roi.size == 0:
            continue

        # stroke density through center
        v = roi[:, roi.shape[1]//2]
        h = roi[roi.shape[0]//2, :]

        v_on = (v > 0).mean()
        h_on = (h > 0).mean()

        # More strict: require both strokes to be reasonably present
        # This filters out simple circles that aren't ⊕
        # Also check that it's not too filled (targets have empty space, unlike dots)
        fill_ratio = (roi > 0).mean()
        if fill_ratio > 0.65:  # Too filled = probably a dot, not a target
            continue
        
        # Stricter + verification: both strokes must be present and reasonably strong
        # This filters out circles that just happen to have some lines through them
        if v_on < 0.35 or h_on < 0.35:
            continue
        
        # Additional check: the + should be roughly centered
        # Check if strokes are strong near center (not just at edges)
        center_v = v[len(v)//4:3*len(v)//4] if len(v) > 4 else v
        center_h = h[len(h)//4:3*len(h)//4] if len(h) > 4 else h
        center_v_on = (center_v > 0).mean() if len(center_v) > 0 else 0
        center_h_on = (center_h > 0).mean() if len(center_h) > 0 else 0
        
        if center_v_on < 0.25 or center_h_on < 0.25:
            continue
            
        bbox = (x-r, y-r, x+r, y+r)
        targets.append((float(x), float(y), float(r), bbox))

    # Deduplicate: remove targets that are too close together (likely duplicates)
    if len(targets) > 1:
        targets_sorted = sorted(targets, key=lambda t: t[1])  # Sort by y
        dedup_targets = []
        for tx, ty, tr, tb in targets_sorted:
            is_duplicate = False
            for dx, dy, dr, db in dedup_targets:
                # If centers are within 2*radius of each other, consider duplicate
                dist = np.sqrt((tx - dx)**2 + (ty - dy)**2)
                if dist < max(tr, dr) * 1.5:
                    is_duplicate = True
                    break
            if not is_duplicate:
                dedup_targets.append((tx, ty, tr, tb))
        targets = dedup_targets

    return targets

def _vertical_ink_mask(bw):
    # keep only vertical-ish strokes
    h, w = bw.shape[:2]
    k = max(7, h // 30)  # adaptive kernel height
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    return vert

def _has_vertical_connection(bw, x, y0, y1):
    x = int(round(x))
    y0, y1 = int(min(y0, y1)), int(max(y0, y1))
    x0, x1 = max(0, x-1), min(bw.shape[1]-1, x+1)

    vert = _vertical_ink_mask(bw)
    strip = vert[y0:y1+1, x0:x1+1]
    if strip.size == 0:
        return False

    ink = (strip > 0).mean()
    return ink > 0.12   # usually lower than before since mask is cleaner


def _find_connected_components(bin_inv):
    """Helper for connected component analysis."""
    bw = (bin_inv > 0).astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    return num, labels, stats, centroids


def detect_crosses_x(bin_inv):
    """
    Detect swap crosses × as small components with two diagonals.
    Returns: List of (cx, cy, size) tuples
    """
    num, labels, stats, centroids = _find_connected_components(bin_inv)
    crosses = []

    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 40 or area > 1200:
            continue
        if w < 8 or h < 8:
            continue
        ar = w / max(1, h)
        if ar < 0.6 or ar > 1.6:
            continue

        cx, cy = centroids[i]

        # ROI
        pad = 2
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(bin_inv.shape[1], x + w + pad)
        y1 = min(bin_inv.shape[0], y + h + pad)
        roi = bin_inv[y0:y1, x0:x1]
        if roi.size == 0:
            continue

        edges = cv2.Canny(roi, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, threshold=15,
            minLineLength=max(6, min(w, h)//2),
            maxLineGap=2
        )
        if lines is None:
            continue

        slopes = []
        for (x1l, y1l, x2l, y2l) in lines[:, 0]:
            dx = (x2l - x1l)
            dy = (y2l - y1l)
            if abs(dx) < 1:
                continue
            m = dy / dx
            slopes.append(m)

        if not slopes:
            continue

        # Need both positive and negative diagonal-ish slopes
        has_pos = any(m > 0.4 for m in slopes)
        has_neg = any(m < -0.4 for m in slopes)
        if not (has_pos and has_neg):
            continue

        size = 0.5 * (w + h)
        crosses.append((float(cx), float(cy), float(size)))

    return crosses


def detect_vertical_segments(bin_inv):
    """
    Detect vertical connection lines (control-to-target, swap connector, etc.).
    Returns: List of (x1, y1, x2, y2) tuples
    """
    h, w = bin_inv.shape[:2]
    
    # Method 1: Morphological approach (preserves thick lines)
    k = max(7, h // 40)  # Smaller kernel to preserve more lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    vert_morph = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel, iterations=1)
    vert_morph = cv2.morphologyEx(vert_morph, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    
    # Method 2: Direct line detection on binary (for thin lines)
    # bin_inv is already binary, so we can use it directly
    # Just apply a vertical filter to enhance vertical lines
    k_vert = max(5, h // 50)
    kernel_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_vert))
    vert_direct = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel_vert)
    
    # Combine both methods (morphological + direct)
    vert = cv2.bitwise_or(vert_morph, vert_direct)

    # More lenient HoughLinesP parameters
    lines = cv2.HoughLinesP(
        vert,
        rho=1,
        theta=np.pi/180,
        threshold=max(20, int(h * 0.04)),  # Even more lenient threshold
        minLineLength=max(10, h // 25),  # Even shorter minimum length
        maxLineGap=15  # Even larger gap tolerance
    )

    out = []
    if lines is not None:
        for (x1, y1, x2, y2) in lines[:, 0]:
            # More lenient vertical check - allow slight tilt (was <= 3)
            # Also accept shorter lines (was >= 15)
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx <= 5 and dy >= 10:  # More lenient: allow 5px horizontal deviation, 10px minimum length
                out.append((x1, y1, x2, y2))
    
    # Deduplicate lines that are very close together
    if len(out) > 1:
        dedup_lines = []
        for line in out:
            x1, y1, x2, y2 = line
            is_duplicate = False
            for existing in dedup_lines:
                ex1, ey1, ex2, ey2 = existing
                # Check if lines are very close (same x within 3px, overlapping y)
                if abs((x1 + x2) / 2 - (ex1 + ex2) / 2) < 3:
                    y_min, y_max = min(y1, y2), max(y1, y2)
                    ey_min, ey_max = min(ey1, ey2), max(ey1, ey2)
                    # Check if y ranges overlap significantly
                    if not (y_max < ey_min or y_min > ey_max):
                        is_duplicate = True
                        break
            if not is_duplicate:
                dedup_lines.append(line)
        out = dedup_lines
    
    return out


def form_swap_pairs(crosses, wire_ys, x_tol=8.0):
    """
    A SWAP is typically two crosses on two different wires at nearly same x.
    Returns: List of (x, y_top, y_bot) tuples
    """
    if len(crosses) < 2 or len(wire_ys) < 2:
        return []

    # Assign each cross to nearest wire
    cross_wire = []
    for idx, (cx, cy, size) in enumerate(crosses):
        wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
        if len(wire_ys_arr) == 0:
            continue
        j = int(np.argmin(np.abs(wire_ys_arr - cy)))
        if abs(float(wire_ys_arr[j]) - float(cy)) <= 10.0:  # y_tol
            cross_wire.append((idx, j, cx, cy))

    # Group by x clusters
    cross_wire.sort(key=lambda t: t[2])
    pairs = []

    i = 0
    while i < len(cross_wire):
        j = i
        xs = [cross_wire[i][2]]
        while j + 1 < len(cross_wire) and abs(cross_wire[j+1][2] - cross_wire[i][2]) <= x_tol:
            j += 1
            xs.append(cross_wire[j][2])

        group = cross_wire[i:j+1]
        wires_in = {}
        for (cidx, wi, cx, cy) in group:
            wires_in.setdefault(wi, []).append((cidx, cx, cy))

        if len(wires_in) >= 2:
            w_sorted = sorted(wires_in.keys())
            top_w = w_sorted[0]
            bot_w = w_sorted[-1]
            top_c = wires_in[top_w][0]
            bot_c = wires_in[bot_w][0]
            x_mean = float(np.mean(xs))
            pairs.append((x_mean, wire_ys[top_w], wire_ys[bot_w]))

        i = j + 1

    return pairs


def link_controls_comprehensive(wires, dots, targets, swap_pairs, vlines, x_tol=20.0):
    """
    Build controlled ops following the robust CX signature:
    1. Start with vertical connector segments
    2. Verify each segment snaps to two different wires
    3. Verify one end has a filled dot (control)
    4. Verify the other end has a target marker (⊕ or X-box)
    
    Returns: List of gate dicts with type "cx", "cz", "cswap", etc.
    """
    links = []
    wire_ys = wires if isinstance(wires, list) else wires
    
    if not wire_ys or len(wire_ys) < 2:
        return links  # Need at least 2 wires for CNOT
    
    wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
    wire_tol = 10.0  # Tolerance for snapping to wires
    
    # Safety check: if we have way too many vertical lines (likely a chart, not a circuit),
    # be much more strict about linking
    is_likely_chart = len(vlines) > 50  # Charts have many vertical bars
    
    # Helper: find nearest wire for a y-coordinate
    def snap_to_wire(y):
        j = int(np.argmin(np.abs(wire_ys_arr - y)))
        if abs(float(wire_ys_arr[j]) - float(y)) <= wire_tol:
            return int(j), float(wire_ys_arr[j])
        return None, None
    
    # Helper: find nearest dot to a point (within tolerance)
    def find_nearest_dot(x, y, tol=x_tol):
        best = None
        best_dist = tol
        for (dx, dy, db) in dots:
            dist = np.sqrt((dx - x)**2 + (dy - y)**2)
            if dist < best_dist:
                best_dist = dist
                best = (dx, dy, db)
        return best
    
    # Helper: find nearest target to a point (within tolerance)
    def find_nearest_target(x, y, tol=x_tol):
        best = None
        best_dist = tol
        for (tx, ty, tr, tb) in targets:
            dist = np.sqrt((tx - x)**2 + (ty - y)**2)
            if dist < best_dist:
                best_dist = dist
                best = (tx, ty, tr, tb)
        return best
    
    # Follow the robust signature: start with vertical connector segments
    if not vlines:
        # If no vertical lines detected, can't form CNOTs using this method
        # (fallback to old method if needed)
        return links
    
    # Safety check: if we have way too many targets, they're likely false positives (chart elements)
    # Real circuits rarely have more than 20-30 CNOT targets
    if len(targets) > 30:
        return links  # Too many targets = likely false positives, don't link anything
    
    # Additional safety: if we have many vertical lines but few verified targets, it's likely a chart
    # Real circuits: roughly 1-2 vertical lines per CNOT (connectors)
    # Charts: many vertical bars but no (or very few) ⊕ targets
    if len(vlines) > 20 and len(targets) < 3:
        return links  # Too many lines, too few targets = chart, don't link anything
    
    # For each vertical connector segment, verify the signature
    for (x1, y1, x2, y2) in vlines:
        # Get line endpoints
        xm = 0.5 * (x1 + x2)  # Average x (line should be vertical)
        y_top, y_bot = sorted([y1, y2])
        
        # Verify line is reasonably vertical
        if abs(x2 - x1) > 5:  # Not vertical enough
            continue
        
        # Step 1: Verify segment snaps to two different wires
        wire_idx_top, wire_y_top = snap_to_wire(y_top)
        wire_idx_bot, wire_y_bot = snap_to_wire(y_bot)
        
        if wire_idx_top is None or wire_idx_bot is None:
            continue  # Line doesn't snap to wires
        
        if wire_idx_top == wire_idx_bot:
            continue  # Same wire - not a CNOT connector
        
        # Step 2: Verify one end has a filled dot (control)
        dot_top = find_nearest_dot(xm, wire_y_top, tol=x_tol)
        dot_bot = find_nearest_dot(xm, wire_y_bot, tol=x_tol)
        
        # Step 3: Verify the other end has a target marker (⊕)
        target_top = find_nearest_target(xm, wire_y_top, tol=x_tol)
        target_bot = find_nearest_target(xm, wire_y_bot, tol=x_tol)
        
        # Form CNOT: dot at one end, target at the other
        # CRITICAL: Ensure we have BOTH dot AND target (not just one)
        # Also ensure they're on different wires (already checked above)
        if dot_top and target_bot:
            # Control on top wire, target on bottom wire
            # Additional validation: ensure target is actually a ⊕ (not just any circle)
            # The target should be from _find_cx_targets which verifies + signs
            links.append({
                "type": "cx",
                "control_center": (dot_top[0], dot_top[1]),
                "target_center": (target_bot[0], target_bot[1]),
            })
        elif dot_bot and target_top:
            # Control on bottom wire, target on top wire
            links.append({
                "type": "cx",
                "control_center": (dot_bot[0], dot_bot[1]),
                "target_center": (target_top[0], target_top[1]),
            })
        # If we have dot but no target, or target but no dot, don't form CNOT
        # This prevents false positives where standalone dots or targets are linked incorrectly
    
    # REMOVED: Fallback logic that links dots to targets without proper signature verification
    # This was causing false positives in charts. We now ONLY use the signature-based approach above.
    # If no links found, it means we don't have proper vertical connectors + dots + targets.

    # Dot + swap_pair => CSWAP
    # Follow similar signature: vertical connector with dot at one end, swap pair at the other
    if len(swap_pairs) > 0:
        for (sp_x, sp_y_top, sp_y_bot) in swap_pairs:
            # Verify swap pair spans two different wires
            wire_idx_top, wire_y_top = snap_to_wire(sp_y_top)
            wire_idx_bot, wire_y_bot = snap_to_wire(sp_y_bot)
            
            if wire_idx_top is None or wire_idx_bot is None:
                continue
            if wire_idx_top == wire_idx_bot:
                continue  # Same wire - not a valid swap pair
            
            # Find vertical line connecting the swap pair
            for (vx1, vy1, vx2, vy2) in vlines:
                vxm = 0.5 * (vx1 + vx2)
                if abs(vxm - sp_x) > x_tol:
                    continue
                vylo, vyhi = sorted([vy1, vy2])
                if vylo <= min(sp_y_top, sp_y_bot) + 5 and vyhi >= max(sp_y_top, sp_y_bot) - 5:
                    # Line connects the swap pair - now find control dot
                    # Check if there's a dot near one end of the line
                    dot_top = find_nearest_dot(sp_x, wire_y_top, tol=x_tol)
                    dot_bot = find_nearest_dot(sp_x, wire_y_bot, tol=x_tol)
                    
                    # CSWAP: control dot can be on either wire, swap pair on the other two
                    if dot_top:
                        links.append({
                            "type": "cswap",
                            "control_center": (dot_top[0], dot_top[1]),
                            "swap_x": sp_x,
                            "swap_y_top": sp_y_top,
                            "swap_y_bot": sp_y_bot,
                        })
                    elif dot_bot:
                        links.append({
                            "type": "cswap",
                            "control_center": (dot_bot[0], dot_bot[1]),
                            "swap_x": sp_x,
                            "swap_y_top": sp_y_top,
                            "swap_y_bot": sp_y_bot,
                        })
                    break  # Found connector for this swap pair

    return links


def detect_cx_from_symbols(img_bgr):
    bw, gray = _binarize_for_symbols(img_bgr)
    wire_ys = _detect_wire_ys(bw)
    dots = _find_control_dots(bw, gray=gray, wire_ys=wire_ys)
    targets = _find_cx_targets(bw, wire_ys=wire_ys)

    cx_pairs = []
    x_tol = 10          # stricter than 14
    dy_max = 220        # cap vertical distance (tune to your crop scale)

    for (tx, ty, tr, tb) in targets:
        best = None
        best_dy = 1e9

        for (dx, dy, db) in dots:
            if abs(dx - tx) > x_tol:
                continue
            ddy = abs(dy - ty)
            if ddy < best_dy:
                best_dy = ddy
                best = (dx, dy, db)

        if best is None:
            continue
        if best_dy > dy_max:
            continue

        dx, dy, db = best

        if _has_vertical_connection(bw, tx, dy, ty):
            cx_pairs.append({
                "type": "cx",
                "control_center": (dx, dy),
                "target_center": (tx, ty),
                "control_bbox": db,
                "target_bbox": tb
            })

    return cx_pairs

# Gate vocabulary and GateExtractor (same as notebook cell 4)
BASE_GATES = {
    "h","x","y","z","s","sdg","t","tdg","id","i",
    "sx","sxdg",
    "rx","ry","rz","rxx","ryy","rzz",
    "u","u1","u2","u3","p","phase",
    "cx","cnot","cz","cy",
    "swap","iswap","cswap",
    "crx","cry","crz","cu","cu1","cu3",
    "ccx","toffoli",
    "reset","barrier",
    # Note: "measure", "meas", "m" removed - measurement is an operation, not a gate
}

RE_ROT  = re.compile(r"^(r[xyz]|rxx|ryy|rzz)\b", re.IGNORECASE)
RE_U    = re.compile(r"^u([123])?$", re.IGNORECASE)
RE_CTRL = re.compile(r"^c{1,3}[a-z0-9]+$", re.IGNORECASE)
RE_GATEISH_HEAD = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,10}([†'`])?$")  # catches MS, fSim, ZZ, M_matrix, etc. (allows underscore)

def build_gate_vocab() -> set:
    vocab = set(BASE_GATES)

    # Qiskit (optional)
    try:
        import qiskit.circuit.library.standard_gates as sg
        for name in dir(sg):
            if name.endswith("Gate"):
                vocab.add(name[:-4].lower())
        vocab |= {"cnot","cx","ccx","toffoli"}
        # Note: "measure" removed - measurement is an operation, not a gate
    except Exception:
        pass

    # Cirq (optional, best effort)
    try:
        import cirq
        for nm in ("rx","ry","rz","cnot","cz","swap","iswap"):
            vocab.add(nm)
        # Note: "measure" removed - measurement is an operation, not a gate
    except Exception:
        pass

    return {g.strip().lower() for g in vocab if isinstance(g, str) and g.strip()}

def _norm_text(t: str) -> str:
    t = (t or "").strip()
    if not t:
        return ""
    t = t.replace("−","-").replace("–","-").replace("—","-")
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def _token_head(t: str) -> str:
    t = _norm_text(t).lower()
    if not t:
        return ""
    t = re.split(r"[\s(]", t, maxsplit=1)[0]
    # keep only leading gate-ish chars (allow underscores for names like "M_matrix")
    t = re.sub(r"^[^a-z0-9_]+", "", t)
    t = re.sub(r"[^a-z0-9_]+$", "", t)
    # Normalize underscores: "m_matrix" -> "mmatrix" for matching
    # But keep original if it helps (actually, let's keep underscore for now)
    return t




NON_GATE_WORDS = {
    # Common quantum computing terms that aren't gates
    "layer", "qubit", "gate", "front", "back",
    # Common figure labels and annotations
    "data", "trained", "state", "states", "input", "output", "result", "results",
    "test", "train", "training", "validation", "error", "errors", "loss", "accuracy",
    "time", "step", "steps", "iteration", "iterations", "epoch", "epochs",
    "value", "values", "score", "scores", "metric", "metrics",
    # Common axis labels and plot terms
    "axis", "axes", "label", "labels", "title", "legend", "plot", "graph", "chart",
    # Note: "x", "y", "z" are NOT included here as they are actual gate names (X, Y, Z gates)
    # Common text in figures
    "figure", "fig", "table", "tab", "equation", "eq", "section", "subsection",
    "method", "algorithm", "approach", "model", "system", "process",
    # Common annotations
    "note", "notes", "see", "above", "below", "left", "right", "top", "bottom",
    "panel", "panels", "subfigure", "subfigures", "part", "parts",
    # Common measurement/experiment terms
    "measurement", "measurements", "experiment", "experiments", "trial", "trials",
    "sample", "samples", "dataset", "datasets", "benchmark", "benchmarks",
    # Common quantum terms that aren't gates
    "circuit", "circuits", "quantum", "classical", "noise", "fidelity",
    "entanglement", "coherence", "decoherence", "superposition",
    # Common abbreviations that aren't gates
    "etc", "eg", "ie", "vs", "ref", "refs",
}

def canonicalize_gate(
    raw_text: str,
    vocab: set,
    bbox: Optional[Tuple[float, float, float, float]] = None,  # (x0,y0,x1,y1)
    img_h: Optional[int] = None
) -> Optional[str]:
    raw_text0 = raw_text  # keep original for word checks
    raw_text = _norm_text(raw_text)
    if not raw_text:
        return None

    # ---- NEW: drop obvious headers/legends (needs bbox + img_h) ----
    # BUT: be more lenient - only filter if text looks like a title/legend, not gate names
    if bbox is not None and img_h is not None:
        x0, y0, x1, y1 = bbox
        # top band = usually titles/legends, but gate labels can also be near top
        # Only filter if it's clearly a title (long text, not a gate name)
        if y1 < 0.10 * img_h:  # More lenient - only filter very top (was 0.12)
            # Check if it's a long title-like text (not a gate)
            if len(raw_text) > 20:  # Long text = likely title, not gate
                return None
            # Short text in top area might still be a gate label, keep it

    raw_low = raw_text0.lower()
    if any(w in raw_low for w in NON_GATE_WORDS):
        return None

    # Drop common legend / entropy curve labels like "S(Q_j)", "S(E_j)", "S₂(M_j)".
    # These are math functions, not quantum S-gates, and they cause plots to be
    # misclassified as circuits when combined with long horizontal lines.
    if re.match(r"^\s*s\s*[_\(]", raw_low):
        return None

    # ---- NEW: reject multi-word tokens unless it's a rotation-like form ----
    if " " in raw_text:
        # allow "Rz(θ)" style only
        head_tmp = _token_head(raw_text)
        if not (RE_ROT.match(head_tmp) or RE_U.match(head_tmp)):
            return None

    head = _token_head(raw_text)
    if not head:
        return None

    # aliases
    if head == "cnot":
        head = "cx"
    # Note: "meas"/"m" -> "measure" removed - measurement is an operation, not a gate

    # known
    if head in vocab:
        return head

    # families
    if RE_ROT.match(head):
        return head
    if RE_U.match(head):
        return head
    if RE_CTRL.match(head):
        return f"UNK:{head}"

    # new/custom gate names (MS, fsim, zz, v† ...)
    if RE_GATEISH_HEAD.match(head):
        if head in {"fig", "figure", "eq", "tab", "table"}:
            return None
        return f"UNK:{head}"

    return None

def bbox_to_rect(bbox: Sequence[Sequence[float]]) -> Tuple[float,float,float,float]:
    xs = [float(p[0]) for p in bbox]
    ys = [float(p[1]) for p in bbox]
    return (min(xs), min(ys), max(xs), max(ys))

def iou(a: Tuple[float,float,float,float], b: Tuple[float,float,float,float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1e-6)
    area_b = max((bx1 - bx0) * (by1 - by0), 1e-6)
    return inter / max(area_a + area_b - inter, 1e-6)

@dataclass
class GateHit:
    gate: str
    raw: str
    conf: float
    bbox: Tuple[float,float,float,float]

def preprocess_for_ocr(img_bgr):
    """
    Preprocess image for OCR. 
    Balance: enhance text visibility without being too aggressive (which can remove text).
    Adaptive: adjust parameters based on image size for better results on large images.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    
    # For large images, we might need different preprocessing
    # Large images often have smaller relative text size
    is_large_image = h > 500 or w > 1000
    
    # Upscale moderately to help OCR detect small text (like single letters X, Y, Z)
    # For large images, use slightly more upscaling to catch small text
    if is_large_image:
        scale_factor = 2.5  # More upscaling for large images
    else:
        scale_factor = 2.0  # Standard upscaling
    gray = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    # Gentle contrast enhancement - too aggressive can remove faint text
    # For large images, use slightly higher contrast
    if is_large_image:
        clahe_limit = 2.2
    else:
        clahe_limit = 2.0
    clahe = cv2.createCLAHE(clipLimit=clahe_limit, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Gentle sharpening - too strong can create artifacts that confuse OCR
    blur = cv2.GaussianBlur(gray, (0, 0), 0.8)
    sharp = cv2.addWeighted(gray, 1.2, blur, -0.2, 0)

    # Adaptive threshold - block size should scale with image size
    # For large images, use larger block size (text is relatively smaller)
    # For small images, use smaller block size (text is relatively larger)
    if is_large_image:
        # Large images: use larger block size to handle varying backgrounds
        # But not too large - we still want to preserve small text
        block_size = 25  # Slightly larger for large images
        C = 6  # Slightly higher for large images
    else:
        # Small/medium images: use smaller block size for better detail
        block_size = 21
        C = 5
    
    # Ensure block_size is odd (required by adaptiveThreshold)
    if block_size % 2 == 0:
        block_size += 1
    
    thr = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size, C
    )
    return cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR)


class GateExtractor:
    def __init__(self, conf_thr: float = 0.45, dedup_iou_thr: float = 1.1):
        # Reduced default confidence threshold from 0.50 to 0.45 to catch more gates
        # Large images often have gates with slightly lower OCR confidence due to scaling
        # Some gates might have slightly lower OCR confidence but are still valid
        self.vocab = build_gate_vocab()
        self.conf_thr = float(conf_thr)
        self.dedup_iou_thr = float(dedup_iou_thr)

        # Import PaddleOCR here (lazy import like notebook separate cell)
        from paddleocr import PaddleOCR
        
        # PaddleOCR < 3.0.0 format
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            show_log=False,
        )
        
    def _flatten_ocr(self, res):
        """
        PaddleOCR < 3.0.0 format: [ [ [poly, (text, conf)], ... ] ]
        Returns: list of (poly, (text, conf))
        """
        items = []
        if not res:
            return items
        
        # PaddleOCR < 3.0.0 returns: [ [ [poly, (text, conf)], ... ] ]
        for page in res:
            if page is None:
                continue
            for line in page:
                if line and len(line) == 2:
                    poly, text_conf = line
                    if isinstance(text_conf, (list, tuple)) and len(text_conf) == 2:
                        items.append((poly, text_conf))
        return items


    
    def extract(self, image_path: str) -> Dict[str, Any]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
    
        # Try preprocessing first (helps with most images)
        img2 = preprocess_for_ocr(img)
    
        # PaddleOCR < 3.0.0: use .ocr() method
        res = self.ocr.ocr(img2, cls=True)
        items = self._flatten_ocr(res)
        
        # Store original image dimensions (needed for coordinate conversion)
        orig_h, orig_w = img.shape[:2]
        is_large_image = orig_h > 500 or orig_w > 1000
        
        # Fallback: if preprocessing found very few tokens, try original image
        # For large images, use a higher threshold (they should have many gates)
        # Large images with many gates (like 20 H + 16 CX = 36+ gates) should have many OCR tokens
        min_tokens_threshold = 15 if is_large_image else 3
        
        if len(items) < min_tokens_threshold:
            # Try OCR on original image (less preprocessing)
            res_orig = self.ocr.ocr(img, cls=True)
            items_orig = self._flatten_ocr(res_orig)
            # Use original if it found significantly more tokens
            if len(items_orig) > len(items) * 1.2:  # 20% more tokens
                items = items_orig
                h, w = img.shape[:2]  # Update dimensions for original image
                used_preprocessed = False
            else:
                h, w = img2.shape[:2]  # Use preprocessed dimensions
                used_preprocessed = True
        else:
            h, w = img2.shape[:2]  # Use preprocessed dimensions
            used_preprocessed = True
        
        # Calculate scale factor for coordinate conversion
        # If we used preprocessed image, OCR bboxes are in preprocessed coordinates
        # But we need original image height for filtering
        scale_factor = h / orig_h if used_preprocessed else 1.0
    
        raw_tokens = []
        hits: List[GateHit] = []

    
        for box, (txt, conf) in items:
            if conf is None:
                continue
            conf = float(conf)
            txt = _norm_text(txt)
            
            # For large images, use slightly lower confidence threshold
            # Large images often have gates with lower OCR confidence due to scaling/preprocessing
            effective_conf_thr = self.conf_thr * 0.95 if is_large_image else self.conf_thr
            
            if conf < effective_conf_thr or not txt:
                continue
    
            raw_tokens.append({"text": txt, "conf": conf, "bbox": box})

            x0, y0 = box[0]
            x1, y1 = box[2]
            # CRITICAL: Use original image height for filtering, not preprocessed height
            # OCR bboxes are in preprocessed coordinates, but filtering should use original dimensions
            # This ensures top-band filtering (y1 < 0.10 * img_h) works correctly
            # Convert bbox coordinates to original image scale for filtering
            if used_preprocessed:
                # Bbox is in preprocessed coordinates, convert to original for filtering
                y0_orig = y0 / scale_factor
                y1_orig = y1 / scale_factor
                img_h_for_filtering = orig_h
            else:
                # Bbox is already in original coordinates
                y0_orig = y0
                y1_orig = y1
                img_h_for_filtering = h
            
            g = canonicalize_gate(txt, self.vocab, bbox=(x0, y0_orig, x1, y1_orig), img_h=img_h_for_filtering)
            if g is None:
                continue
            
            # Convert bbox to original image coordinates for consistency
            # OCR bbox is in preprocessed coordinates if used_preprocessed
            if used_preprocessed:
                # Convert all bbox points to original coordinates
                box_orig = [[p[0] / scale_factor, p[1] / scale_factor] for p in box]
                bbox_rect = bbox_to_rect(box_orig)
            else:
                bbox_rect = bbox_to_rect(box)
    
            hits.append(GateHit(gate=g, raw=txt, conf=conf, bbox=bbox_rect))
    
        # dedup + outputs (same as your code)
        hits_sorted = sorted(hits, key=lambda x: (-x.conf, x.gate))
        dedup: List[GateHit] = []
        for h in hits_sorted:
            keep = True
            for d in dedup:
                # Only deduplicate if same gate type AND high spatial overlap
                # Note: dedup_iou_thr of 1.1 means "never deduplicate" (IOU is 0-1)
                # If you want to deduplicate overlapping gates, use threshold like 0.7
                if h.gate == d.gate:
                    overlap_iou = iou(h.bbox, d.bbox)
                    # If threshold > 1.0, it's disabled. Otherwise, deduplicate on high overlap
                    if self.dedup_iou_thr <= 1.0 and overlap_iou >= self.dedup_iou_thr:
                        keep = False
                        break
            if keep:
                dedup.append(h)
    
        gates = [h.gate for h in dedup]
        
        # Debug: show what OCR detected before symbol detection
        # print(f"DEBUG: OCR gates before symbol detection: {gates} (count: {len(gates)})")
        
        # Comprehensive symbol detection (like notebook)
        bw, gray = _binarize_for_symbols(img)  # use ORIGINAL img
        wire_ys = _detect_wire_ys(bw)
        
        # Detect all symbols (pass gray and wire_ys for better detection)
        dots = _find_control_dots(bw, gray=gray, wire_ys=wire_ys)
        
        # Additional filter: if wires detected, only keep dots near wires
        # But be VERY lenient - control dots might be slightly off-wire due to rendering
        # Only filter if we have MANY dots (likely false positives), otherwise keep all
        if wire_ys and len(wire_ys) > 0 and len(dots) > 0:
            # If we have very few dots (< 4), don't filter at all - they're likely all valid
            if len(dots) < 4:
                # Keep all dots - we need them!
                pass
            else:
                # Only filter if we have many dots (might have false positives)
                filtered_dots = []
                wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
                for (dx, dy, db) in dots:
                    j = int(np.argmin(np.abs(wire_ys_arr - dy)))
                    if abs(float(wire_ys_arr[j]) - float(dy)) <= 30.0:  # Very lenient - 30px tolerance
                        filtered_dots.append((dx, dy, db))
                # Only apply filter if it doesn't remove too many dots
                if len(filtered_dots) >= len(dots) * 0.6:  # Keep if at least 60% pass
                    dots = filtered_dots
                # Otherwise, keep original dots (they might be valid even if not perfectly on wire)
        
        # Pass wire_ys to filter targets (only accept targets near wires)
        targets = _find_cx_targets(bw, wire_ys=wire_ys)  # Already checks for + inside
        
        # Fallback: if no targets found with + verification, try simple circles
        # (some ⊕ symbols might not have strong + detection)
        if not targets and wire_ys:
            circles = _hough_circles(gray)
            for (cx, cy, r) in circles:
                # Filter by size
                if r < 5 or r > 25:
                    continue
                # Snap to wire
                wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
                j = int(np.argmin(np.abs(wire_ys_arr - cy)))
                if abs(float(wire_ys_arr[j]) - float(cy)) <= 10.0:
                    # Accept as target even without + verification if on wire
                    bbox = (cx-r, cy-r, cx+r, cy+r)
                    targets.append((float(cx), float(cy), float(r), bbox))
        
        crosses = detect_crosses_x(bw)
        vlines = detect_vertical_segments(bw)
        swap_pairs = form_swap_pairs(crosses, wire_ys) if wire_ys else []
        
        # Comprehensive linking (⊕ targets)
        control_links = link_controls_comprehensive(wire_ys, dots, targets, swap_pairs, vlines)
        
        # Safety check: if we have way too many links, it's likely a chart/graph, not a circuit
        # Reject if we have more than 50 CNOT links (circuits rarely have that many)
        if len(control_links) > 50:
            # This is likely a chart or graph, not a quantum circuit
            # Only keep links if we have reasonable numbers of dots and targets
            if len(dots) > 20 or len(targets) > 20:
                # Too many dots/targets = likely false positives from chart elements
                control_links = []  # Reject all links
            else:
                # Keep only a reasonable number of links (top 20 by confidence/quality)
                # For now, just limit to first 20 to prevent chart misclassification
                control_links = control_links[:20]
        
        # Also link control dots to OCR-detected X/Z gates (when X/Z gates are used as targets)
        # This handles circuits where X/Z gate boxes are targets, not ⊕ symbols
        # Follow the same signature: vertical connector + dot at one end + X-box at the other
        if dots and wire_ys and len(dots) > 0 and vlines:
            wire_ys_arr = np.asarray(wire_ys, dtype=np.float32)
            wire_tol = 10.0
            
            for hit in dedup:
                gate_name = hit.gate.lower()
                if gate_name not in ("x", "z"):
                    continue
                    
                # Get gate center from bbox
                x0, y0, x1, y1 = hit.bbox
                gate_cx = (x0 + x1) / 2.0
                gate_cy = (y0 + y1) / 2.0
                
                # Find nearest wire for the gate (X-box target)
                j = int(np.argmin(np.abs(wire_ys_arr - gate_cy)))
                gate_wire_y = wire_ys_arr[j]
                if abs(gate_wire_y - gate_cy) > wire_tol:
                    continue  # Gate not on a wire
                
                # Look for vertical connector segments that end at this X-box
                for (vx1, vy1, vx2, vy2) in vlines:
                    vxm = 0.5 * (vx1 + vx2)
                    if abs(vxm - gate_cx) > 15.0:  # x_tol
                        continue
                    
                    vylo, vyhi = sorted([vy1, vy2])
                    # Check if line ends near the gate
                    if abs(vyhi - gate_cy) > wire_tol and abs(vylo - gate_cy) > wire_tol:
                        continue  # Line doesn't end at the gate
                    
                    # Find which end is at the gate
                    if abs(vyhi - gate_cy) <= wire_tol:
                        # Gate is at bottom end, look for dot at top end
                        other_y = vylo
                    else:
                        # Gate is at top end, look for dot at bottom end
                        other_y = vyhi
                    
                    # Find wire for the other end
                    other_wire_idx = int(np.argmin(np.abs(wire_ys_arr - other_y)))
                    other_wire_y = wire_ys_arr[other_wire_idx]
                    if abs(other_wire_y - other_y) > wire_tol:
                        continue  # Other end not on a wire
                    
                    if other_wire_idx == j:
                        continue  # Same wire - not a CNOT
                    
                    # Find nearest dot at the other end
                    nearest_dot = None
                    best_dist = 15.0  # x_tol
                    for (dx, dy, db) in dots:
                        dist = np.sqrt((dx - vxm)**2 + (dy - other_wire_y)**2)
                        if dist < best_dist:
                            best_dist = dist
                            nearest_dot = (dx, dy, db)
                    
                    if nearest_dot:
                        # Found: vertical connector + dot at one end + X-box at the other
                        # CRITICAL: Verify this is actually a CNOT, not just a standalone X gate
                        # Check: the vertical line should connect the dot to the X gate
                        # The line should span from dot's wire to gate's wire
                        dot_wire_idx = int(np.argmin(np.abs(wire_ys_arr - nearest_dot[1])))
                        dot_wire_y = wire_ys_arr[dot_wire_idx]
                        
                        # Verify the vertical line actually connects these two wires
                        line_spans_dot_to_gate = False
                        if abs(vylo - dot_wire_y) <= wire_tol and abs(vyhi - gate_wire_y) <= wire_tol:
                            line_spans_dot_to_gate = True
                        elif abs(vyhi - dot_wire_y) <= wire_tol and abs(vylo - gate_wire_y) <= wire_tol:
                            line_spans_dot_to_gate = True
                        
                        if line_spans_dot_to_gate:
                            # Valid CNOT: vertical connector connects dot to X-box
                            gate_type = "cx" if gate_name == "x" else "cz"
                            control_links.append({
                                "type": gate_type,
                                "control_center": (nearest_dot[0], nearest_dot[1]),
                                "target_center": (gate_cx, gate_cy),
                                "target_is_gate_box": True,  # Flag to indicate this is a gate box, not ⊕
                            })
                        # If line doesn't span dot to gate, it's likely a standalone X gate, not a CNOT target
        
        # If we found very few dots, try using dots without wire filtering (like old method does)
        # This helps when wire detection is imperfect
        if len(dots) < 3:
            dots_no_wire_filter = _find_control_dots(bw, gray=gray)  # Without wire_ys filtering
            # If we found more dots without wire filtering, use those (but still filter by position)
            if len(dots_no_wire_filter) > len(dots):
                # Use the dots without wire filtering, but apply a light position filter
                h_img, w_img = bw.shape[:2]
                x_min = 0.05 * w_img  # Drop very left margin
                x_max = 0.95 * w_img  # Drop very right margin
                filtered = []
                for (dx, dy, db) in dots_no_wire_filter:
                    if x_min <= dx <= x_max:  # Within reasonable x bounds
                        filtered.append((dx, dy, db))
                if len(filtered) > len(dots):
                    dots = filtered
        
        # Store symbol counts for debugging (can be accessed from result)
        symbol_debug = {
            "wires": len(wire_ys),
            "dots": len(dots),
            "targets": len(targets),
            "crosses": len(crosses),
            "vlines": len(vlines),
            "swap_pairs": len(swap_pairs),
            "control_links": len(control_links),
        }
        
        # Add detected gates from symbol linking
        # IMPORTANT: Only add CX gates that were properly verified via signature
        # Don't add standalone X/Z gates as CX - they should remain as X/Z
        cx_count_new = 0
        comprehensive_cx_positions = []  # Track positions for deduplication
        
        # Track which X/Z gates are used as CNOT targets (so we don't double-count them)
        xz_gates_used_as_targets = set()
        
        for link in control_links:
            gate_type = link["type"].lower()
            if gate_type == "cx":
                # Verify this is a proper CNOT (has both control and target)
                if "control_center" in link and "target_center" in link:
                    gates.append("cx")
                    cx_count_new += 1
                    comprehensive_cx_positions.append((link["control_center"], link["target_center"]))
                    
                    # If target is an X-box, mark it so we don't also count it as standalone X
                    if link.get("target_is_gate_box", False):
                        target_center = link["target_center"]
                        xz_gates_used_as_targets.add((target_center[0], target_center[1]))
            elif gate_type == "cswap":
                gates.append("cswap")
            elif gate_type == "cz":
                # Verify this is a proper CZ (has both control and target)
                if "control_center" in link and "target_center" in link:
                    gates.append("cz")
                    # If target is a Z-box, mark it so we don't also count it as standalone Z
                    if link.get("target_is_gate_box", False):
                        target_center = link["target_center"]
                        xz_gates_used_as_targets.add((target_center[0], target_center[1]))
        
        # Remove X/Z gates from OCR list if they were used as CNOT targets
        # This prevents double-counting: a gate used as CNOT target shouldn't also be listed as standalone X/Z
        if xz_gates_used_as_targets:
            filtered_gates = []
            for gate in gates:
                if gate.lower() in ("x", "z"):
                    # Check if this gate's position matches a target position
                    # We need to find the gate hit to get its bbox
                    gate_is_target = False
                    for h in dedup:
                        if h.gate.lower() == gate.lower():
                            x0, y0, x1, y1 = h.bbox
                            gate_cx = (x0 + x1) / 2.0
                            gate_cy = (y0 + y1) / 2.0
                            # Check if this gate position matches any target
                            for (tx, ty) in xz_gates_used_as_targets:
                                if abs(gate_cx - tx) < 20.0 and abs(gate_cy - ty) < 20.0:
                                    gate_is_target = True
                                    break
                            if gate_is_target:
                                break
                    if not gate_is_target:
                        filtered_gates.append(gate)
                else:
                    filtered_gates.append(gate)
            gates = filtered_gates
        
        # DISABLED: Old CX detection method (detect_cx_from_symbols_v4)
        # Reason: It uses HoughCircles to find ANY circles as targets, not verified ⊕ symbols
        # This causes false positives in charts/graphs where circles are detected but aren't ⊕ targets
        # The signature-based comprehensive method is more robust and should handle all valid circuits
        # 
        # If the comprehensive method finds 0 CNOTs but we have verified ⊕ targets, that indicates
        # a problem with the signature-based approach that should be fixed, rather than falling back
        # to a less robust method that causes false positives.
        
        # Note: We don't deduplicate by gate name here because:
        # - Multiple instances of the same gate type are valid (e.g., 4 'ry' gates)
        # - OCR hits are already deduplicated by spatial overlap (IOU)
        # - Symbol-detected gates (CX, etc.) are already unique per detection
        
        counts = dict(Counter(gates))
        unknown_labels = sorted({g[4:] for g in gates if g.startswith("UNK:")})
    
        # reduce memory pressure in long runs
        del res, items, img, img2
        gc.collect()
    
        return {
            "gate_list": gates,
            "gate_counts": counts,
            "unknown_gate_labels": unknown_labels,
            "gate_hits": [{"gate": h.gate, "raw": h.raw, "conf": h.conf, "bbox": h.bbox} for h in dedup],
            "ocr_tokens": raw_tokens,
            "symbol_debug": symbol_debug,  # Debug info about detected symbols
        }
