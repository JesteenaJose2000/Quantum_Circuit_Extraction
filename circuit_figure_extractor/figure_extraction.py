"""
Figure Extraction Module.

This module provides functions for extracting figures from PDF documents.
It handles both embedded raster images and vector graphics (circuit diagrams).

Key functionality:
    - Detect embedded images and vector clusters on PDF pages
    - Associate figures with their captions
    - Crop and save figure regions
    - Validate extracted images (filter out black/white empty images)

Functions:
    get_embedded_images_for_page: Extract embedded images from a page
    get_vector_clusters: Find vector graphics regions on a page
    get_text_block_rects: Get text block locations (for filtering)
    find_best_figure_rect: Find the figure region above a caption
    is_pixmap_mostly_black_or_white: Check if image is empty
    save_crop: Crop and save a region from a PDF page
    extract_captions: Extract figure captions from a document
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import fitz  # PyMuPDF

from .config import (
    CAPTION_START_RE,
    MIN_CLUSTER_AREA,
    MAX_VERTICAL_DISTANCE,
    MIN_TEXT_BLOCK_LENGTH,
    CROP_MARGIN,
    CROP_ZOOM,
    BLACK_WHITE_THRESHOLD,
)
from .pdf_utils import normalize_pdf_text


# =============================================================================
# Image and Vector Graphics Detection
# =============================================================================

def get_embedded_images_for_page(
    page: fitz.Page,
    doc: fitz.Document
) -> List[Dict]:
    """
    Extract embedded images from a PDF page.
    
    Retrieves all embedded raster images on the page along with their
    bounding boxes and raw image bytes.
    
    Args:
        page: PyMuPDF page object
        doc: PyMuPDF document object (needed for image extraction)
        
    Returns:
        List of dictionaries with keys:
            - xref: PDF object reference ID
            - bbox: Tuple (x0, y0, x1, y1) of image position
            - ext: File extension (png, jpg, etc.)
            - bytes: Raw image data
            
    Example:
        >>> doc = fitz.open("paper.pdf")
        >>> images = get_embedded_images_for_page(doc[0], doc)
        >>> print(f"Found {len(images)} images")
    """
    images = []
    
    # Get image info with xrefs for extraction
    img_info_list = page.get_image_info(xrefs=True)
    
    for info in img_info_list:
        xref = info.get("xref", 0)
        if not xref:
            continue
        
        bbox = info.get("bbox")
        if bbox is None:
            continue
        
        # Extract coordinates
        if isinstance(bbox, fitz.Rect):
            x0, y0, x1, y1 = bbox.x0, bbox.y0, bbox.x1, bbox.y1
        else:
            x0, y0, x1, y1 = bbox
        
        # Validate bbox
        if x1 <= x0 or y1 <= y0:
            continue
        
        try:
            base = doc.extract_image(xref)
            image_bytes = base.get("image")
            
            # Skip empty images
            if not image_bytes or len(image_bytes) == 0:
                continue
            
            images.append({
                "xref": xref,
                "bbox": (x0, y0, x1, y1),
                "ext": base.get("ext", "png"),
                "bytes": image_bytes,
            })
        except Exception:
            # Skip images that can't be extracted
            continue
    
    return images


def get_vector_clusters(
    page: fitz.Page,
    min_area: float = MIN_CLUSTER_AREA
) -> List[Tuple[float, float, float, float]]:
    """
    Find regions of vector graphics on a PDF page.
    
    Uses PyMuPDF's drawing clustering to identify areas containing
    vector graphics such as circuit diagrams, line art, etc.
    
    Filters out:
        - Very small clusters (likely noise)
        - Extremely thin/tall clusters (likely artifacts)
    
    Args:
        page: PyMuPDF page object
        min_area: Minimum area (points²) for a cluster to be included
        
    Returns:
        List of bounding boxes as (x0, y0, x1, y1) tuples
    """
    drawings = page.get_drawings()
    
    # Filter out drawings with no items
    meaningful_drawings = [d for d in drawings if len(d.get("items", [])) > 0]
    
    if not meaningful_drawings:
        return []
    
    rects = page.cluster_drawings(drawings=meaningful_drawings)
    clusters = []
    
    for r in rects:
        if isinstance(r, fitz.Rect):
            x0, y0, x1, y1 = r.x0, r.y0, r.x1, r.y1
        else:
            x0, y0, x1, y1 = r
        
        # Validate bbox
        if x1 <= x0 or y1 <= y0:
            continue
        
        area = (x1 - x0) * (y1 - y0)
        if area >= min_area:
            # Check aspect ratio to filter artifacts
            aspect_ratio = (x1 - x0) / (y1 - y0) if (y1 - y0) > 0 else 0
            if 0.05 <= aspect_ratio <= 20:  # Skip extremely thin/tall
                clusters.append((x0, y0, x1, y1))
    
    return clusters


def get_text_block_rects(
    page: fitz.Page,
    min_text_length: int = MIN_TEXT_BLOCK_LENGTH
) -> List[Tuple[float, float, float, float]]:
    """
    Get bounding boxes of text blocks on a page.
    
    Used to exclude text regions from figure extraction, preventing
    body text from being included in figure crops.
    
    Args:
        page: PyMuPDF page object
        min_text_length: Minimum character count for a block to be "text"
                        (shorter blocks like "a", "b", "c" labels are ignored)
        
    Returns:
        List of bounding boxes as (x0, y0, x1, y1) tuples
    """
    text_rects = []
    blocks = page.get_text("blocks") or []
    
    for b in blocks:
        if len(b) < 5:
            continue
        
        x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or "")
        text = txt.strip()
        
        if len(text) >= min_text_length:
            text_rects.append((x0, y0, x1, y1))
    
    return text_rects


# =============================================================================
# Figure Region Detection
# =============================================================================

def find_best_figure_rect(
    page: fitz.Page,
    doc: fitz.Document,
    caption_rect: fitz.Rect,
    used_rects: Optional[Set[Tuple[float, float, float, float]]] = None
) -> Tuple[Optional[fitz.Rect], Optional[bytes], str]:
    """
    Find the figure region above a caption.
    
    Searches for embedded images and vector clusters above the caption,
    combines related elements, and returns the bounding box for cropping.
    
    Strategy:
        1. Collect all images/clusters above the caption (within max distance)
        2. Filter out elements that overlap with text blocks
        3. Union related elements to capture multi-part figures
        4. Return the combined bounding box
    
    Args:
        page: PyMuPDF page object
        doc: PyMuPDF document object
        caption_rect: Bounding box of the figure caption
        used_rects: Set of already-used figure regions (to avoid duplicates)
        
    Returns:
        Tuple of (rect, image_bytes, extension) where:
            - rect: Bounding box to crop (None if no figure found)
            - image_bytes: Always None (we crop from page)
            - extension: Always "png" for page crops
    """
    cy0 = caption_rect.y0
    cx0, cx1 = caption_rect.x0, caption_rect.x1
    caption_center_x = (cx0 + cx1) / 2.0
    page_width = page.rect.width
    
    # Get text blocks to exclude
    text_blocks = get_text_block_rects(page)
    
    def rect_is_used(bbox_tuple: Tuple[float, float, float, float]) -> bool:
        """Check if a rect overlaps significantly with used rects."""
        if used_rects is None:
            return False
        
        x0, y0, x1, y1 = bbox_tuple
        for used_x0, used_y0, used_x1, used_y1 in used_rects:
            overlap_x0 = max(x0, used_x0)
            overlap_y0 = max(y0, used_y0)
            overlap_x1 = min(x1, used_x1)
            overlap_y1 = min(y1, used_y1)
            
            if overlap_x1 > overlap_x0 and overlap_y1 > overlap_y0:
                overlap_area = (overlap_x1 - overlap_x0) * (overlap_y1 - overlap_y0)
                rect_area = (x1 - x0) * (y1 - y0)
                used_area = (used_x1 - used_x0) * (used_y1 - used_y0)
                if overlap_area > 0.5 * min(rect_area, used_area):
                    return True
        return False
    
    def overlaps_with_text(bbox_tuple: Tuple[float, float, float, float]) -> bool:
        """Check if element overlaps significantly with text."""
        x0, y0, x1, y1 = bbox_tuple
        elem_area = (x1 - x0) * (y1 - y0)
        
        if elem_area <= 0:
            return False
        
        for tx0, ty0, tx1, ty1 in text_blocks:
            overlap_x0 = max(x0, tx0)
            overlap_y0 = max(y0, ty0)
            overlap_x1 = min(x1, tx1)
            overlap_y1 = min(y1, ty1)
            
            if overlap_x1 > overlap_x0 and overlap_y1 > overlap_y0:
                overlap_area = (overlap_x1 - overlap_x0) * (overlap_y1 - overlap_y0)
                text_area = (tx1 - tx0) * (ty1 - ty0)
                # More lenient: reject only if text block is large and overlaps significantly
                # This allows figure labels and small annotations
                if text_area > 500:  # Only check large text blocks (likely body text)
                    if overlap_area > 0.5 * elem_area or overlap_area > 0.5 * text_area:
                        return True
        return False
    
    # Get all elements
    page_images = get_embedded_images_for_page(page, doc)
    vector_clusters = get_vector_clusters(page)
    
    figure_elements = []
    
    # Collect embedded images above caption (excluding text regions)
    for img in page_images:
        x0, y0, x1, y1 = img["bbox"]
        
        if rect_is_used((x0, y0, x1, y1)):
            continue
        
        # Filter out images that overlap with text
        if overlaps_with_text((x0, y0, x1, y1)):
            continue
        
        # Allow figures above caption (primary case) or very close to caption
        # Most figures are above their captions
        if y1 <= cy0 + MAX_VERTICAL_DISTANCE + 50:  # More lenient: allow up to MAX_DIST + 50
            # Calculate vertical distance (positive if figure is above caption)
            if y1 < cy0:
                # Figure is above caption
                vertical_dist = cy0 - y1
                if vertical_dist <= MAX_VERTICAL_DISTANCE:
                    elem_center_x = (x0 + x1) / 2.0
                    caption_third_start = max(0, caption_center_x - page_width / 3)
                    caption_third_end = min(page_width, caption_center_x + page_width / 3)
                    
                    # Accept if horizontally aligned with caption
                    if (x1 >= cx0 - 50 and x0 <= cx1 + 50) or \
                       (caption_third_start <= elem_center_x <= caption_third_end):
                        figure_elements.append((x0, y0, x1, y1))
            elif y1 <= cy0 + 50:
                # Figure is very close to caption (same line or slightly below)
                # This handles edge cases where figure and caption are side-by-side
                elem_center_x = (x0 + x1) / 2.0
                caption_third_start = max(0, caption_center_x - page_width / 3)
                caption_third_end = min(page_width, caption_center_x + page_width / 3)
                
                # Accept if horizontally aligned with caption
                if (x1 >= cx0 - 50 and x0 <= cx1 + 50) or \
                   (caption_third_start <= elem_center_x <= caption_third_end):
                    figure_elements.append((x0, y0, x1, y1))
    
    # Collect vector clusters above caption (excluding text regions)
    for c in vector_clusters:
        x0, y0, x1, y1 = c
        
        if rect_is_used((x0, y0, x1, y1)):
            continue
        
        if overlaps_with_text((x0, y0, x1, y1)):
            continue
        
        # Allow figures above caption (primary case) or very close to caption
        if y1 <= cy0 + MAX_VERTICAL_DISTANCE + 50:  # More lenient: allow up to MAX_DIST + 50
            # Calculate vertical distance (positive if figure is above caption)
            if y1 < cy0:
                # Figure is above caption
                vertical_dist = cy0 - y1
                if vertical_dist <= MAX_VERTICAL_DISTANCE:
                    elem_center_x = (x0 + x1) / 2.0
                    caption_third_start = max(0, caption_center_x - page_width / 3)
                    caption_third_end = min(page_width, caption_center_x + page_width / 3)
                    
                    # Accept if horizontally aligned with caption
                    if (x1 >= cx0 - 50 and x0 <= cx1 + 50) or \
                       (caption_third_start <= elem_center_x <= caption_third_end):
                        figure_elements.append((x0, y0, x1, y1))
            elif y1 <= cy0 + 50:
                # Figure is very close to caption (same line or slightly below)
                # This handles edge cases where figure and caption are side-by-side
                elem_center_x = (x0 + x1) / 2.0
                caption_third_start = max(0, caption_center_x - page_width / 3)
                caption_third_end = min(page_width, caption_center_x + page_width / 3)
                
                # Accept if horizontally aligned with caption
                if (x1 >= cx0 - 50 and x0 <= cx1 + 50) or \
                   (caption_third_start <= elem_center_x <= caption_third_end):
                    figure_elements.append((x0, y0, x1, y1))
    
    if not figure_elements:
        return None, None, "png"
    
    # Group related figure elements using a clustering approach
    # Elements are related if they're close to each other or form a cohesive figure
    def elements_overlap_or_close(elem1, elem2, gap_threshold=50):
        """Check if two elements overlap or are close enough to be part of same figure."""
        x0_1, y0_1, x1_1, y1_1 = elem1
        x0_2, y0_2, x1_2, y1_2 = elem2
        
        # Check overlap
        overlap_x0 = max(x0_1, x0_2)
        overlap_y0 = max(y0_1, y0_2)
        overlap_x1 = min(x1_1, x1_2)
        overlap_y1 = min(y1_1, y1_2)
        
        if overlap_x1 > overlap_x0 and overlap_y1 > overlap_y0:
            return True
        
        # Check if close horizontally (for side-by-side panels)
        if (overlap_x1 > overlap_x0 - gap_threshold and 
            abs(y0_1 - y0_2) < 100 and abs(y1_1 - y1_2) < 100):
            return True
        
        # Check if close vertically (for stacked panels)
        if (overlap_y1 > overlap_y0 - gap_threshold and
            abs(x0_1 - x0_2) < 100 and abs(x1_1 - x1_2) < 100):
            return True
        
        return False
    
    # Find closest element to caption
    closest_elem = min(figure_elements, key=lambda e: cy0 - e[3])
    
    # Start with closest element and grow the cluster
    selected = [closest_elem]
    remaining = [e for e in figure_elements if e != closest_elem]
    
    # Greedily add elements that are related to any element in selected
    changed = True
    while changed:
        changed = False
        for elem in remaining[:]:  # Copy list to iterate safely
            for sel_elem in selected:
                if elements_overlap_or_close(elem, sel_elem, gap_threshold=80):
                    selected.append(elem)
                    remaining.remove(elem)
                    changed = True
                    break
    
    # Also include elements that are within a reasonable vertical range of the caption
    # This helps capture multi-panel figures that span vertically
    caption_top = min(e[1] for e in selected)
    caption_bottom = max(e[3] for e in selected)
    vertical_range = caption_bottom - caption_top
    
    # Add elements that are within the expanded vertical range
    for elem in remaining[:]:
        x0, y0, x1, y1 = elem
        # Check if element is within reasonable vertical range
        if (y1 >= caption_top - 100 and y0 <= caption_bottom + 100):
            # Check horizontal alignment with selected elements
            selected_x0 = min(e[0] for e in selected)
            selected_x1 = max(e[2] for e in selected)
            
            # If horizontally aligned or overlapping, include it
            if (x1 >= selected_x0 - 150 and x0 <= selected_x1 + 150):
                selected.append(elem)
                remaining.remove(elem)
    
    if not selected:
        selected = [closest_elem]
    
    # Union all selected elements
    union_x0 = min(e[0] for e in selected)
    union_y0 = min(e[1] for e in selected)
    union_x1 = max(e[2] for e in selected)
    union_y1 = max(e[3] for e in selected)
    
    if union_x1 <= union_x0 or union_y1 <= union_y0:
        return None, None, "png"
    
    # Return the union rect without any text trimming
    # Text filtering is already done when collecting figure elements,
    # so we preserve the full bounding box to avoid cutting off figure parts
    return fitz.Rect(union_x0, union_y0, union_x1, union_y1), None, "png"


# =============================================================================
# Image Validation and Saving
# =============================================================================

def is_pixmap_mostly_black_or_white(
    pix: fitz.Pixmap,
    threshold: float = BLACK_WHITE_THRESHOLD,
    sample_rate: int = 100
) -> bool:
    """
    Check if a pixmap is mostly black or white (empty/invalid).
    
    Uses pixel sampling for efficiency - checks every Nth pixel instead
    of scanning all pixels.
    
    Args:
        pix: PyMuPDF Pixmap object
        threshold: Fraction of pixels that must be black/white to return True
        sample_rate: Check every Nth pixel (higher = faster but less accurate)
        
    Returns:
        True if the image is mostly black or white (likely empty/invalid)
    """
    if pix.width <= 0 or pix.height <= 0:
        return True
    
    # Convert to RGB if needed
    if pix.colorspace and pix.colorspace.name not in ["DeviceRGB", "RGB"]:
        rgb_pix = fitz.Pixmap(fitz.csRGB, pix)
        samples = bytes(rgb_pix.samples)
    else:
        rgb_pix = None
        samples = bytes(pix.samples)
    
    if not samples or len(samples) < 3:
        if rgb_pix:
            rgb_pix = None
        return True
    
    sampled_pixels = 0
    black_or_white_count = 0
    step = max(1, sample_rate)
    
    for i in range(0, len(samples) - 2, step * 3):
        r = samples[i]
        g = samples[i + 1]
        b = samples[i + 2]
        
        # Black: all channels < 10, White: all channels > 245
        if (r < 10 and g < 10 and b < 10) or (r > 245 and g > 245 and b > 245):
            black_or_white_count += 1
        sampled_pixels += 1
    
    if rgb_pix:
        rgb_pix = None
    
    if sampled_pixels == 0:
        return True
    
    return (black_or_white_count / sampled_pixels) >= threshold


def save_crop(
    page: fitz.Page,
    clip: fitz.Rect,
    out_path: Path,
    zoom: float = CROP_ZOOM
) -> bool:
    """
    Crop and save a region from a PDF page as an image.
    
    Validates the region, renders it at the specified zoom level,
    checks for invalid (black/white) content, and saves as PNG.
    
    Args:
        page: PyMuPDF page object
        clip: Bounding box to crop
        out_path: Output file path
        zoom: Rendering zoom factor (higher = better quality)
        
    Returns:
        True if image was saved successfully, False if invalid
        
    Raises:
        ValueError: If clip rect is invalid or outside page bounds
    """
    # Validate clip rect
    if clip.width <= 0 or clip.height <= 0:
        raise ValueError(f"Invalid clip rect: width={clip.width}, height={clip.height}")
    
    # Ensure clip is within page bounds
    clip = clip & page.rect
    if clip.width <= 0 or clip.height <= 0:
        raise ValueError("Clip rect outside page bounds")
    
    mat = fitz.Matrix(zoom, zoom)
    
    try:
        pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
    except Exception:
        pix = page.get_pixmap(matrix=mat, clip=clip)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
    
    if pix.width <= 0 or pix.height <= 0:
        raise ValueError(f"Invalid pixmap dimensions: {pix.width}x{pix.height}")
    
    # Check for empty images
    if is_pixmap_mostly_black_or_white(pix):
        pix = None
        return False
    
    # Convert to RGB if needed
    if pix.colorspace.name not in ["DeviceRGB", "RGB"]:
        rgb_pix = fitz.Pixmap(fitz.csRGB, pix)
        pix = rgb_pix
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(out_path))
    pix = None
    
    return True


# =============================================================================
# Caption Extraction
# =============================================================================

def extract_captions(
    doc: fitz.Document,
    want_figs: Set[int]
) -> List[Tuple[int, int, str, fitz.Rect]]:
    """
    Extract figure captions from a PDF document.
    
    Searches all pages for text blocks that start with "Figure N" or "Fig. N"
    and returns their page index, figure number, text, and bounding box.
    
    Args:
        doc: PyMuPDF document object
        want_figs: Set of figure numbers to extract (others are ignored)
        
    Returns:
        List of tuples: (page_index, figure_number, caption_text, bounding_rect)
    """
    captions = []
    
    for page_idx in range(len(doc)):
        blocks = doc[page_idx].get_text("blocks") or []
        
        for b in blocks:
            if len(b) < 5:
                continue
            
            x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], (b[4] or "")
            text = normalize_pdf_text(txt)
            
            match = CAPTION_START_RE.match(text)
            if match:
                fig_no = int(match.group(1))
                if fig_no in want_figs:
                    captions.append((
                        page_idx,
                        fig_no,
                        text,
                        fitz.Rect(x0, y0, x1, y1)
                    ))
    
    return captions


def extract_figures_from_pdf(
    doc: fitz.Document,
    want_figs: Set[int],
    output_dir: Path,
    arxiv_id: str
) -> List[Tuple[int, int, str, Path]]:
    """
    Extract figures from a PDF document.
    
    High-level function that finds captions, locates figure regions,
    crops and saves them.
    
    Args:
        doc: PyMuPDF document object
        want_figs: Set of figure numbers to extract
        output_dir: Directory to save extracted images
        arxiv_id: Paper ID (used in output filenames)
        
    Returns:
        List of tuples: (page_index, figure_number, caption_text, image_path)
    """
    from collections import defaultdict
    
    captions = extract_captions(doc, want_figs)
    
    # Group by page
    captions_by_page = defaultdict(list)
    for caption in captions:
        captions_by_page[caption[0]].append(caption)
    
    used_figures_per_page: Dict[int, Set[Tuple[float, float, float, float]]] = defaultdict(set)
    results = []
    
    for page_idx in sorted(captions_by_page.keys()):
        page_captions = captions_by_page[page_idx]
        page_captions.sort(key=lambda c: c[3].y0)
        
        page = doc[page_idx]
        used_rects = used_figures_per_page[page_idx]
        
        for _, fig_no, caption_text, cap_rect in page_captions:
            fig_rect, _, ext = find_best_figure_rect(page, doc, cap_rect, used_rects)
            
            if fig_rect is None:
                continue
            
            if fig_rect.width < 50 or fig_rect.height < 50:
                continue
            
            used_rects.add((fig_rect.x0, fig_rect.y0, fig_rect.x1, fig_rect.y1))
            
            out_path = output_dir / arxiv_id / f"{arxiv_id}_p{page_idx+1}_fig{fig_no}.{ext}"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            try:
                clip = fitz.Rect(
                    fig_rect.x0 - CROP_MARGIN,
                    fig_rect.y0 - CROP_MARGIN,
                    fig_rect.x1 + CROP_MARGIN,
                    fig_rect.y1 + CROP_MARGIN
                ) & page.rect
                
                if save_crop(page, clip, out_path):
                    results.append((page_idx, fig_no, caption_text, out_path))
            except Exception:
                continue
    
    return results

