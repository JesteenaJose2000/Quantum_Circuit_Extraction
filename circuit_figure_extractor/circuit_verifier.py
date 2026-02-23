"""
Circuit Verifier - CV-based verification that an image is a quantum circuit.
"""

import cv2
import numpy as np
import re
from typing import Dict, Any, Optional

DIGIT_RE = re.compile(r"^\d+(\.\d+)?$")

AXIS_TOKENS = {
    "x", "y", "z",
    "x1", "y1", "z1",
    "x2", "y2", "z2",
    "x₁", "y₁", "z₁",
    "x₂", "y₂", "z₂",
}


def _count_numeric_tokens(ocr_tokens):
    n = 0
    for t in ocr_tokens:
        s = str(t.get("text", "")).strip()
        if DIGIT_RE.match(s):
            n += 1
    return n


def _count_axis_tokens(ocr_tokens):
    n = 0
    for t in ocr_tokens:
        s = str(t.get("text", "")).strip().lower()
        s = s.replace(" ", "")
        if s in AXIS_TOKENS:
            n += 1
    return n


def detect_wire_count(img_bgr, min_len_frac=0.35, y_merge_px=8):
    """Count distinct long horizontal lines (wires)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=80,
        minLineLength=int(min_len_frac * w),
        maxLineGap=12
    )
    ys = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if abs(y1 - y2) <= 2:
                ys.append((y1 + y2) / 2)

    ys.sort()
    merged = []
    for y in ys:
        if not merged or abs(y - merged[-1]) > y_merge_px:
            merged.append(y)
        else:
            merged[-1] = 0.5 * (merged[-1] + y)

    return len(merged)


def detect_big_circle(img_bgr):
    """Heuristic: big circles are common in Bloch sphere figures."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    h, w = gray.shape[:2]
    minR = int(min(h, w) * 0.18)
    maxR = int(min(h, w) * 0.48)

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 3,
        param1=110,
        param2=28,
        minRadius=minR,
        maxRadius=maxR
    )
    return circles is not None


def detect_plot_axes(img_bgr):
    """Heuristic: plots often have one long horizontal axis + one long vertical axis."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=120,
        minLineLength=int(0.55 * min(h, w)),
        maxLineGap=6
    )
    long_h = long_v = 0
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dy <= 3 and dx >= 0.55 * w:
                long_h += 1
            if dx <= 3 and dy >= 0.55 * h:
                long_v += 1
    return (long_h >= 1) and (long_v >= 1)


def verify_circuit_image(image_path, ocr_out: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Decide if an image is really a circuit.
    
    Args:
        image_path: Path to the image file
        ocr_out: Optional dict from GateExtractor.extract() with keys:
                 ocr_tokens, gate_list, gate_counts
                 If None, only CV-based checks are performed.
    
    Returns:
        dict with is_circuit (bool) + diagnostics
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return {"is_circuit": False, "reason": "unreadable_image"}

    wire_count = detect_wire_count(img)
    big_circle = detect_big_circle(img)
    plot_axes = detect_plot_axes(img)

    # OCR-based checks (if available)
    if ocr_out is not None:
        ocr_tokens = ocr_out.get("ocr_tokens", [])
        axis_tok_n = _count_axis_tokens(ocr_tokens)
        num_tok_n = _count_numeric_tokens(ocr_tokens)
        gates = ocr_out.get("gate_list", [])
        known_gate_hits = sum(1 for g in gates if isinstance(g, str) and (not g.startswith("UNK:")) and (g != "cx"))
        cx_count = int(ocr_out.get("gate_counts", {}).get("cx", 0))
    else:
        axis_tok_n = 0
        num_tok_n = 0
        known_gate_hits = 0
        cx_count = 0

    # ---- hard rejects ----
    bloch_reject = (big_circle and axis_tok_n >= 2 and wire_count < 2 and known_gate_hits == 0)
    plot_reject = (plot_axes and num_tok_n >= 12)

    # ---- positive evidence for circuits ----
    # Relaxed: wire_count >= 1 and known gates/cx found
    circuit_positive = (wire_count >= 2) and (known_gate_hits >= 2)

    is_circuit = bool(circuit_positive and not (bloch_reject or plot_reject))

    reason = []
    if is_circuit:
        reason.append("wire+gate")
    if bloch_reject:
        reason.append("bloch_reject")
    if plot_reject:
        reason.append("plot_reject")
    if not reason:
        reason.append("insufficient_evidence")

    return {
        "is_circuit": is_circuit,
        "reason": "|".join(reason),
        "wire_count": wire_count,
        "known_gate_hits": known_gate_hits,
        "cx_count": cx_count,
        "axis_token_count": axis_tok_n,
        "numeric_token_count": num_tok_n,
        "big_circle": bool(big_circle),
        "plot_axes": bool(plot_axes),
    }
