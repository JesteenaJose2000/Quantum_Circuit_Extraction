#!/usr/bin/env python3
"""
Main Module - Circuit Figure Extractor.

This module provides the main entry points for extracting circuit figures
from arXiv PDFs. It combines all components (classifier, PDF processing,
figure extraction, mention scoring) into high-level functions.

Functions:
    process_arxiv: Process a single arXiv paper
    run_batch: Process multiple papers from a list file

Usage:
    # As a script
    python -m circuit_figure_extractor.main --paperlist papers.txt --max-pdfs 30
    
    # As a module
    from circuit_figure_extractor import run_batch
    run_batch("papers.txt", max_pdfs=30, text_model_path="models/classifier.pt")
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import fitz  # PyMuPDF

from .config import (
    OUT_DIR,
    CSV_OUT,
    MIN_FIGURE_WIDTH,
    MIN_FIGURE_HEIGHT,
    MIN_IMAGE_BYTES,
    CROP_MARGIN,
    CROP_ZOOM,
)
from .pdf_utils import download_arxiv_pdf
from .mention_scoring import figure_scores_from_mentions, get_description_positions
from .figure_extraction import (
    extract_captions,
    find_best_figure_rect,
    save_crop,
    get_embedded_images_for_page,
    get_vector_clusters,
)
from .circuit_verifier import verify_circuit_image



# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ExtractedFigure:
    """
    Data class representing an extracted figure.
    
    Attributes:
        arxiv_id: arXiv paper identifier
        fig_no: Figure number in the paper
        page: Page number (1-indexed)
        caption: Full caption text
        image_path: Path to saved image file
        mention_contexts_json: JSON string of mention contexts
        mention_score: Number of circuit-related mentions
        gates_json: JSON string of gate list
        gate_count: Total number of gates detected
    """
    arxiv_id: str
    fig_no: int
    page: int
    caption: str
    image_path: str
    mention_contexts_json: str
    mention_score: int
    text_positions_json: str = "[]"
    gates_json: str = "[]"
    gate_count: int = 0


# =============================================================================
# Single Paper Processing
# =============================================================================

def process_arxiv(
    arxiv_id: str,
    text_model_path: Optional[Path],
    delay: float = 3.0,
    gate_extractor=None,
) -> List[ExtractedFigure]:
    """
    Process a single arXiv paper to extract circuit figures.
    
    This function:
        1. Downloads the PDF from arXiv (if not cached)
        2. Analyzes text to find circuit-related figure mentions
        3. Extracts and crops figures that pass the classifier
        4. Saves images and returns metadata
    
    Args:
        arxiv_id: arXiv paper ID (e.g., "2401.12345")
        text_model_path: Path to trained classifier checkpoint
        delay: Seconds to wait before downloading (rate limiting)
        gate_extractor: Optional GateExtractor instance for OCR-based verification
        
    Returns:
        List of ExtractedFigure objects for all extracted figures
        
    Example:
        >>> figures = process_arxiv("2401.12345", Path("models/classifier.pt"))
        >>> for fig in figures:
        ...     print(f"Figure {fig.fig_no} saved to {fig.image_path}")
    """
    # Download PDF
    pdf_path = download_arxiv_pdf(arxiv_id, delay)
    doc = fitz.open(pdf_path)
    
    # Score figures by mentions
    fig_score, _, full_context = figure_scores_from_mentions(
        doc,
        text_model_path=text_model_path,
    )
    
    if not fig_score:
        return []
    
    want_figs = set(fig_score.keys())
    
    # Get captions with bounding boxes
    captions = extract_captions(doc, want_figs)
    
    # Group captions by page
    captions_by_page: Dict[int, List] = defaultdict(list)
    for caption in captions:
        captions_by_page[caption[0]].append(caption)
    
    # Track used figure regions per page
    used_figures_per_page: Dict[int, Set[Tuple[float, float, float, float]]] = defaultdict(set)
    
    results = []
    
    # Process each page
    for page_idx in sorted(captions_by_page.keys()):
        page_captions = captions_by_page[page_idx]
        page_captions.sort(key=lambda c: c[3].y0)  # Sort by vertical position
        
        page = doc[page_idx]
        used_rects = used_figures_per_page[page_idx]
        
        for _, fig_no, caption, cap_rect in page_captions:
            # Find figure region
            fig_rect, image_bytes, ext = find_best_figure_rect(
                page, doc, cap_rect, used_rects
            )
            
            if fig_rect is None:
                # Try to use embedded image if available and no vector graphics found
                page_images = get_embedded_images_for_page(page, doc)
                if page_images:
                    # Find image closest to caption
                    cy0 = cap_rect.y0
                    cx0, cx1 = cap_rect.x0, cap_rect.x1
                    best_img = None
                    min_dist = float('inf')
                    
                    # More lenient search for embedded images
                    from .config import MAX_VERTICAL_DISTANCE
                    max_search_dist = MAX_VERTICAL_DISTANCE + 100
                    
                    for img in page_images:
                        x0, y0, x1, y1 = img["bbox"]
                        img_center_x = (x0 + x1) / 2.0
                        caption_center_x = (cx0 + cx1) / 2.0
                        
                        # Check if image is near caption (more lenient search)
                        # Allow images above or slightly below caption
                        vertical_ok = (y1 <= cy0 + max_search_dist)  # Above or near caption
                        horizontal_ok = (
                            (x1 >= cx0 - 150 and x0 <= cx1 + 150) or  # Overlaps with caption horizontally
                            abs(img_center_x - caption_center_x) < 200  # Close to caption center
                        )
                        
                        if vertical_ok and horizontal_ok:
                            # Calculate distance (prefer images above caption)
                            if y1 < cy0:
                                dist = abs(img_center_x - caption_center_x) + (cy0 - y1)
                            else:
                                dist = abs(img_center_x - caption_center_x) + (y1 - cy0) * 2  # Penalize images below
                            
                            if dist < min_dist:
                                min_dist = dist
                                best_img = img
                    
                    if best_img:
                        x0, y0, x1, y1 = best_img["bbox"]
                        fig_rect = fitz.Rect(x0, y0, x1, y1)
                        image_bytes = best_img.get("bytes")
                        ext = best_img.get("ext", "png")
            
            if fig_rect is None:
                # Last resort: try a very lenient search for ANY image/cluster near caption
                from .config import MAX_VERTICAL_DISTANCE
                
                cy0 = cap_rect.y0
                cx0, cx1 = cap_rect.x0, cap_rect.x1
                page_width = page.rect.width
                
                # Try embedded images with very lenient criteria
                page_images = get_embedded_images_for_page(page, doc)
                vector_clusters = get_vector_clusters(page)
                
                all_candidates = []
                
                # Collect all embedded images
                for img in page_images:
                    x0, y0, x1, y1 = img["bbox"]
                    # Very lenient: any image within 500 points vertically and 300 points horizontally
                    if abs((x0 + x1) / 2 - (cx0 + cx1) / 2) < 300 and y1 <= cy0 + 500:
                        all_candidates.append(("image", (x0, y0, x1, y1), img))
                
                # Collect all vector clusters
                for cluster in vector_clusters:
                    x0, y0, x1, y1 = cluster
                    # Very lenient: any cluster within 500 points vertically and 300 points horizontally
                    if abs((x0 + x1) / 2 - (cx0 + cx1) / 2) < 300 and y1 <= cy0 + 500:
                        all_candidates.append(("cluster", (x0, y0, x1, y1), None))
                
                if all_candidates:
                    # Find the closest candidate to caption
                    best_candidate = None
                    min_dist = float('inf')
                    
                    for cand_type, (x0, y0, x1, y1), img_data in all_candidates:
                        center_x = (x0 + x1) / 2
                        center_y = (y0 + y1) / 2
                        caption_center_x = (cx0 + cx1) / 2
                        
                        # Distance metric: prefer items above caption, closer horizontally
                        if y1 < cy0:
                            dist = abs(center_x - caption_center_x) + (cy0 - y1) * 0.5
                        else:
                            dist = abs(center_x - caption_center_x) + (y1 - cy0) * 1.5
                        
                        if dist < min_dist:
                            min_dist = dist
                            best_candidate = (cand_type, (x0, y0, x1, y1), img_data)
                    
                    if best_candidate:
                        cand_type, (x0, y0, x1, y1), img_data = best_candidate
                        fig_rect = fitz.Rect(x0, y0, x1, y1)
                        if img_data and cand_type == "image":
                            image_bytes = img_data.get("bytes")
                            ext = img_data.get("ext", "png")
                        else:
                            image_bytes = None
                            ext = "png"
            
            if fig_rect is None:
                print(f"  WARNING: Could not find figure region for fig {fig_no} (caption at y={cap_rect.y0:.1f})")
                continue
            
            # Validate dimensions
            if fig_rect.width <= 0 or fig_rect.height <= 0:
                print(f"  WARNING: Invalid figure rect for fig {fig_no}")
                continue
            
            if fig_rect.width < MIN_FIGURE_WIDTH or fig_rect.height < MIN_FIGURE_HEIGHT:
                print(f"  WARNING: Figure {fig_no} too small, skipping")
                continue
            
            # Mark as used
            used_rects.add((fig_rect.x0, fig_rect.y0, fig_rect.x1, fig_rect.y1))
            
            # Output path (flat, no subfolders)
            out_img = OUT_DIR / f"{arxiv_id}_p{page_idx+1}_fig{fig_no}.{ext}"
            
            # Save image
            try:
                if image_bytes is not None:
                    # Embedded image
                    if len(image_bytes) < MIN_IMAGE_BYTES:
                        print(f"  WARNING: Image bytes too small for fig {fig_no}")
                        continue
                    
                    with open(out_img, "wb") as f:
                        f.write(image_bytes)
                    
                    if out_img.stat().st_size < MIN_IMAGE_BYTES:
                        out_img.unlink()
                        print(f"  WARNING: Saved image too small for fig {fig_no}")
                        continue
                else:
                    # Crop from page
                    clip = fitz.Rect(
                        fig_rect.x0 - CROP_MARGIN,
                        fig_rect.y0 - CROP_MARGIN,
                        fig_rect.x1 + CROP_MARGIN,
                        fig_rect.y1 + CROP_MARGIN
                    ) & page.rect
                    
                    if clip.width <= 0 or clip.height <= 0:
                        print(f"  WARNING: Invalid clip for fig {fig_no}")
                        continue
                    
                    if not save_crop(page, clip, out_img, zoom=CROP_ZOOM):
                        print(f"  WARNING: Figure {fig_no} is mostly black/white")
                        continue
                
                # Verify saved file
                if not out_img.exists() or out_img.stat().st_size == 0:
                    print(f"  WARNING: Failed to save fig {fig_no}")
                    continue
                    
            except Exception as e:
                print(f"  ERROR saving fig {fig_no}: {e}")
                if out_img.exists():
                    try:
                        out_img.unlink()
                    except:
                        pass
                continue
            
            # Extract gates using OCR (if extractor provided)
            ocr_out = {}
            gates_list = []
            gate_count = 0
            
            if gate_extractor is not None:
                try:
                    ocr_out = gate_extractor.extract(str(out_img))
                    gates_list = ocr_out.get("gate_list", [])
                    gate_count = len(gates_list)
                except Exception as e:
                    print(f"  WARNING: Gate extraction failed for fig {fig_no}: {e}")
            else:
                print("Warning GateExtractor unavailable. Please rerun to make sure the Dataset Quality.") 
            
            # Verify it's actually a circuit using CV checks + OCR info
            verify_result = verify_circuit_image(out_img, ocr_out if ocr_out else None)
            
            if not verify_result["is_circuit"]:
                # Not a valid circuit - delete and skip
                reason = verify_result.get('reason', 'unknown')
                wire_count = verify_result.get('wire_count', 0)
                gate_count = verify_result.get('known_gate_hits', 0)
                print(f"  REJECTED fig {fig_no}: {reason} (wires={wire_count}, gates={gate_count})")
                try:
                    out_img.unlink()
                except:
                    pass
                continue
            
            # Store result
            mentions_with_positions = full_context.get(fig_no, [])  # List[Tuple[page_idx, text, char_start, char_end]]
            score = fig_score.get(fig_no, 0)

            # Extract just the text for JSON storage (backward compatibility)
            mentions_text_only = [text for _, text, _, _ in mentions_with_positions]

            # Build positions list: caption position + mention positions
            # Caption position (still need to find it, then convert to 1-based)
            positions = []
            try:
                caption_positions = get_description_positions(doc, [(page_idx, caption)])
                if caption_positions:
                    # Convert from 0-based to 1-based page number
                    (cap_page_0, cap_start), (_, cap_end) = caption_positions[0]
                    positions.append(((cap_page_0 + 1, cap_start), (cap_page_0 + 1, cap_end)))
            except Exception:
                # Use 1-based page number
                positions.append(((page_idx + 1, -1), (page_idx + 1, -1)))
            
            # Add mention positions (already captured when found, already 1-based)
            for page_num_mention, text, char_start, char_end in mentions_with_positions:
                if char_start != -1 and char_end != -1:
                    positions.append(((page_num_mention, char_start), (page_num_mention, char_end)))
                else:
                    positions.append(((page_num_mention, -1), (page_num_mention, -1)))
            
            results.append(ExtractedFigure(
                arxiv_id=arxiv_id,
                fig_no=fig_no,
                page=page_idx + 1,
                caption=caption,
                image_path=str(out_img),
                mention_contexts_json=json.dumps(mentions_text_only, ensure_ascii=False),
                mention_score=int(score),
                text_positions_json=json.dumps(positions, ensure_ascii=False),
                gates_json=json.dumps(gates_list, ensure_ascii=False),
                gate_count=gate_count,
            ))
    
    return results


# =============================================================================
# Batch Processing
# =============================================================================

def run_batch(
    paperlist: str = "paper_list_30.txt",
    target_figures: int = 250,
    delay: float = 3.0,
    text_model_path: str = "models/circuit_text_classifier.pt",
    gate_extractor=None,
) -> None:
    """
    Process arXiv papers until target number of figures is extracted.
    
    Reads paper IDs from a text file and processes papers until the
    target number of valid circuit figures is reached.
    
    Args:
        paperlist: Path to text file with arXiv IDs (one per line)
        target_figures: Stop after extracting this many figures (default: 250)
        delay: Seconds between downloads (rate limiting)
        text_model_path: Path to trained classifier checkpoint
        gate_extractor: Optional GateExtractor instance for OCR-based verification
        
    Output:
        - Extracted figure images in outputs/images_30/
        - CSV summary at outputs/circuit_results.csv
        
    Example:
        >>> from gate_extractor import GateExtractor
        >>> gate_extractor = GateExtractor()
        >>> run_batch(
        ...     paperlist="papers.txt",
        ...     target_figures=250,
        ...     gate_extractor=gate_extractor
        ... )
        [1] 2401.12345
          -> 3 figures (total: 3/250)
        ...
        Target reached! Extracted 251 figures from 87 papers.
    """
    paperlist_path = Path(paperlist)
    model_path = Path(text_model_path) if text_model_path else None
    
    # Clear existing CSV
    if CSV_OUT.exists():
        CSV_OUT.unlink()
    
    # Read all paper IDs
    with open(paperlist_path) as f:
        all_ids = [
            ln.strip().replace("arXiv:", "")
            for ln in f if ln.strip()
        ]
    
    # Per-paper circuit counts:
    #   - None  -> paper not processed (target reached before this ID)
    #   - 0     -> processed but no circuit figures found (or error)
    #   - >0    -> number of circuit figures extracted
    paper_counts: Dict[str, Optional[int]] = {arxiv_id: None for arxiv_id in all_ids}
    
    total_figures = 0
    papers_processed = 0
    
    # Process papers
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "arxiv_id", "fig_no", "page", "caption",
            "image_path", "mention_score", "mention_contexts_json",
            "text_positions_json",
            "gates", "gate_count"
        ])
        
        for i, arxiv_id in enumerate(all_ids, 1):
            # Check if target reached
            if total_figures >= target_figures:
                print(f"\n✓ Target reached! Extracted {total_figures} figures from {papers_processed} papers.")
                break
            
            print(f"[{i}] {arxiv_id}")
            
            try:
                figures = process_arxiv(
                    arxiv_id,
                    text_model_path=model_path,
                    gate_extractor=gate_extractor,
                    delay=delay,
                )
                
                # Write one row per extracted figure
                for fig in figures:
                    writer.writerow([
                        fig.arxiv_id,
                        fig.fig_no,
                        fig.page,
                        fig.caption,
                        fig.image_path,
                        fig.mention_score,
                        fig.mention_contexts_json,
                        fig.text_positions_json,
                        fig.gates_json,
                        fig.gate_count,
                    ])
                
                # Update per-paper count (0 if no figures)
                figure_count = len(figures) if figures else 0
                paper_counts[arxiv_id] = figure_count
                
                total_figures += figure_count
                papers_processed += 1
                print(f"  -> {figure_count} figures (total: {total_figures}/{target_figures})")
                
            except Exception as e:
                # Treat errors as processed with zero valid figures
                print(f"  ERROR: {e}")
                paper_counts[arxiv_id] = 0
        else:
            # Exhausted all papers without reaching target
            print(f"\n⚠ Processed all {len(all_ids)} papers.")
    
    print(f"\nDone. Extracted {total_figures} figures from {papers_processed} papers.")
    print(f"CSV: {CSV_OUT}")
    
    # -------------------------------------------------------------------------
    # Per-paper summary CSV (arxiv_id, circuit_count)
    #   - circuit_count > 0 : paper processed, that many figures found
    #   - circuit_count == 0: paper processed, but no figures passed filters
    #   - circuit_count == "" (blank): paper not processed (after target reached)
    # -------------------------------------------------------------------------
    counts_csv_path = paperlist_path.with_name(f"{paperlist_path.stem}_counts.csv")
    with open(counts_csv_path, "w", newline="", encoding="utf-8") as f_counts:
        writer = csv.DictWriter(f_counts, fieldnames=["arxiv_id", "circuit_count"])
        writer.writeheader()
        for arxiv_id in all_ids:
            count = paper_counts.get(arxiv_id)
            row = {
                "arxiv_id": arxiv_id,
                "circuit_count": "" if count is None else int(count),
            }
            writer.writerow(row)
    
    print(f"Per-paper summary CSV: {counts_csv_path}")


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Command-line interface entry point."""
    parser = argparse.ArgumentParser(
        description="Extract circuit figures from arXiv PDFs"
    )
    parser.add_argument(
        "--paperlist",
        default="paper_list_30.txt",
        help="Path to text file with arXiv IDs"
    )
    parser.add_argument(
        "--target-figures",
        type=int,
        default=250,
        help="Stop after extracting this many figures (default: 250)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Seconds between downloads"
    )
    parser.add_argument(
        "--model",
        default="models/circuit_text_classifier.pt",
        help="Path to classifier checkpoint"
    )
    
    args = parser.parse_args()
    
    run_batch(
        paperlist=args.paperlist,
        target_figures=args.target_figures,
        delay=args.delay,
        text_model_path=args.model,
    )


if __name__ == "__main__":
    main()

