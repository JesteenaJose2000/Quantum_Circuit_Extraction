"""
Figure Mention Scoring Module.

This module analyzes PDF documents to find figure mentions in the text
and scores them based on circuit-relevance using the text classifier.

The scoring process:
    1. Extract figure captions from the document
    2. Find figure mentions in body text (e.g., "see Figure 3")
    3. Build context windows around mentions (column-aware)
    4. Score contexts with the circuit classifier
    5. Return figures that have circuit-related mentions

Functions:
    figure_scores_from_mentions: Main function for mention-based scoring
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import fitz  # PyMuPDF

from .config import CAPTION_START_RE, MENTION_RE
from .classifier import get_text_classifier
from .pdf_utils import normalize_pdf_text, split_sentences


def figure_scores_from_mentions(
    doc: fitz.Document,
    text_model_path: Optional[Path],
    window: int = 1,
    debug: bool = False,
) -> Tuple[Dict[int, float], Dict[int, List[str]], Dict[int, List[Tuple[int, str]]]]:
    """
    Score figures based on circuit-related mentions in the document.
    
    This function implements a "mentions-first" approach to figure extraction:
        1. Finds all figure captions in the document
        2. Locates references to figures in body text
        3. Builds context windows around mentions (respecting column layout)
        4. Uses the trained classifier to filter circuit-related contexts
        5. Returns scores and evidence for qualifying figures
    
    The column-aware context building handles two-column layouts correctly,
    preventing context from crossing column boundaries inappropriately.
    
    Args:
        doc: PyMuPDF document object
        text_model_path: Path to trained classifier checkpoint
        window: Number of sentences to include before/after mention
        debug: If True, log column detection details for each page
        
    Returns:
        Tuple of three dictionaries (keyed by figure number):
            - fig_score: Number of circuit-related contexts found
            - fig_evidence: List of contexts that passed classifier
            - fig_full_context: List of (page_number, context, char_start, char_end) tuples for all mentions
                where page_number is 1-based, and char_start/char_end are character positions in the normalized page text (-1 if not found)
            
    Example:
        >>> doc = fitz.open("paper.pdf")
        >>> scores, evidence, contexts = figure_scores_from_mentions(
        ...     doc, Path("models/classifier.pt")
        ... )
        >>> for fig_no, score in scores.items():
        ...     print(f"Figure {fig_no}: {score} circuit mentions")
    """
    fig_score: Dict[int, float] = {}
    fig_evidence: Dict[int, List[str]] = {}
    fig_full_context: Dict[int, List[Tuple[int, str, int, int]]] = {}
    
    # Collect captions and mentions separately
    # Captions: Dict[fig_no, List[(page_idx, caption_text)]]
    fig_captions: Dict[int, List[Tuple[int, str]]] = {}
    # Mentions: Dict[fig_no, List[(page_idx, mention_context, char_start, char_end)]]
    fig_mentions: Dict[int, List[Tuple[int, str, int, int]]] = {}
    
    # Get classifier
    text_clf = get_text_classifier(text_model_path)
    
    # ==========================================================================
    # Step 1: Collect all captions
    # ==========================================================================
    
    fig_caption_normalized: Dict[int, Set[str]] = {}
    
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        blocks = page.get_text("blocks") or []
        
        for b in blocks:
            if len(b) < 5:
                continue
            
            txt = b[4] or ""
            text = normalize_pdf_text(txt)
            
            match = CAPTION_START_RE.match(text)
            if match:
                fig_no = int(match.group(1))
                # Store 1-based page number
                fig_captions.setdefault(fig_no, []).append((page_idx + 1, text))
                
                # Store normalized version for deduplication
                if fig_no not in fig_caption_normalized:
                    fig_caption_normalized[fig_no] = set()
                fig_caption_normalized[fig_no].add(text.lower().strip())
    
    # ==========================================================================
    # Step 2: Collect mentions with column-aware context windows
    # ==========================================================================
    
    def detect_columns_robust(blocks, page_width):
        """
        Detect two-column layout using 1D k-means clustering on x-centers.
        
        Returns:
            (has_columns: bool, column_split_x: float)
        """
        # Collect candidate blocks (ignore wide spanning blocks)
        candidate_x_centers = []
        for b in blocks:
            if len(b) < 5:
                continue
            x0, x1 = b[0], b[2]
            txt = b[4] or ""
            text = " ".join(t.strip() for t in txt.splitlines() if t.strip())
            if not text.strip():
                continue
            
            block_width = x1 - x0
            # Ignore blocks wider than 65% of page (likely titles, equations, captions)
            if block_width > 0.65 * page_width:
                continue
            
            x_center = (x0 + x1) / 2.0
            candidate_x_centers.append(x_center)
        
        if len(candidate_x_centers) < 6:
            return False, page_width / 2
        
        # Simple 1D k-means (k=2) on x-centers
        # Initialize centers as percentiles
        sorted_centers = sorted(candidate_x_centers)
        left_center = sorted_centers[int(len(sorted_centers) * 0.25)]
        right_center = sorted_centers[int(len(sorted_centers) * 0.75)]
        
        # Iterate 10 times
        for _ in range(10):
            # Assign to nearest center
            left_cluster = []
            right_cluster = []
            for x in candidate_x_centers:
                dist_left = abs(x - left_center)
                dist_right = abs(x - right_center)
                if dist_left < dist_right:
                    left_cluster.append(x)
                else:
                    right_cluster.append(x)
            
            # Recompute means
            if left_cluster:
                left_center = sum(left_cluster) / len(left_cluster)
            if right_cluster:
                right_center = sum(right_cluster) / len(right_cluster)
        
        # Sort centers
        if left_center > right_center:
            left_center, right_center = right_center, left_center
        
        # Check if separation is significant
        separation = right_center - left_center
        if separation < 0.25 * page_width:
            return False, page_width / 2
        
        column_split_x = (left_center + right_center) / 2
        return True, column_split_x
    
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_width = page.rect.width
        blocks = page.get_text("blocks") or []
        
        # Build normalized page text once for position tracking
        page_raw_text = page.get_text("text") or ""
        page_normalized_text = normalize_pdf_text(page_raw_text)
        
        # Detect column layout using robust method
        has_columns, column_split_x = detect_columns_robust(blocks, page_width)
        
        if debug:
            print(f"\n[DEBUG] Page {page_idx + 1}:")
            print(f"  has_columns={has_columns}, column_split_x={column_split_x:.1f}")
            if has_columns:
                # Recompute centers for display
                candidate_x_centers = []
                for b in blocks:
                    if len(b) < 5:
                        continue
                    x0, x1 = b[0], b[2]
                    block_width = x1 - x0
                    if block_width > 0.65 * page_width:
                        continue
                    txt = b[4] or ""
                    text = " ".join(t.strip() for t in txt.splitlines() if t.strip())
                    if text.strip():
                        candidate_x_centers.append((x0 + x1) / 2.0)
                if candidate_x_centers:
                    left_cluster = [x for x in candidate_x_centers if x < column_split_x]
                    right_cluster = [x for x in candidate_x_centers if x >= column_split_x]
                    if left_cluster:
                        left_mean = sum(left_cluster) / len(left_cluster)
                    else:
                        left_mean = 0
                    if right_cluster:
                        right_mean = sum(right_cluster) / len(right_cluster)
                    else:
                        right_mean = page_width
                    print(f"  left_center={left_mean:.1f}, right_center={right_mean:.1f}")
        
        # Build three separate sentence streams: col_sents[0], col_sents[1], span_sents
        col_sents: List[List[Tuple[str, float]]] = [[], []]  # [left_col, right_col]
        span_sents: List[Tuple[str, float]] = []  # spanning blocks
        
        for b in blocks:
            if len(b) < 5:
                continue
            x0, y0, x1, y1 = b[0], b[1], b[2], b[3]
            txt = b[4] or ""
            # Normalize block text to handle hyphenation consistently
            text = normalize_pdf_text(txt)
            if not text.strip():
                continue
            
            block_width = x1 - x0
            x_center = (x0 + x1) / 2.0
            
            # Determine if block spans columns
            spanning_block = False
            col_id = 0
            
            if has_columns:
                # Check if block is wide enough to span or crosses split line
                if block_width > 0.65 * page_width or (x0 < column_split_x < x1):
                    spanning_block = True
                else:
                    col_id = 0 if x_center < column_split_x else 1
            else:
                col_id = 0
                spanning_block = False
            
            # Split block text into sentences
            block_sents = split_sentences(text)
            
            # Append to appropriate stream
            for sent in block_sents:
                if sent.strip():
                    if spanning_block:
                        span_sents.append((sent, y0))
                    else:
                        col_sents[col_id].append((sent, y0))
        
        # Sort each stream by y0 only
        col_sents[0].sort(key=lambda t: t[1])
        col_sents[1].sort(key=lambda t: t[1])
        span_sents.sort(key=lambda t: t[1])
        
        if debug:
            print(f"  col_sents[0] (left): {len(col_sents[0])} sentences")
            print(f"  col_sents[1] (right): {len(col_sents[1])} sentences")
            print(f"  span_sents: {len(span_sents)} sentences")
        
        # Process mentions in each column stream separately
        for col_id in [0, 1]:
            col_stream = col_sents[col_id]
            for i, (sent, sent_y) in enumerate(col_stream):
                match = MENTION_RE.search(sent)
                if not match:
                    continue
                
                fig_no = int(match.group(1))
                
                # Build context window from SAME column stream only
                context_sents = []
                
                # Previous sentences (within window, same column)
                for j in range(i - 1, max(-1, i - window - 1), -1):
                    if j >= 0:
                        context_sents.insert(0, col_stream[j][0])
                
                context_sents.append(sent)
                
                # Next sentences (within window, same column)
                for j in range(i + 1, min(len(col_stream), i + window + 1)):
                    context_sents.append(col_stream[j][0])
                
                ctx = " ".join(context_sents)
                ctx_normalized = ctx.lower().strip()
                
                # Skip if this is just the caption repeated
                is_duplicate = False
                if fig_no in fig_caption_normalized:
                    for caption_norm in fig_caption_normalized[fig_no]:
                        # Exact match
                        if ctx_normalized == caption_norm:
                            is_duplicate = True
                            break
                        
                        # Context starts with caption + space
                        if ctx_normalized.startswith(caption_norm + " "):
                            is_duplicate = True
                            break
                        
                        # Caption starts with context + space (context is prefix of caption)
                        if caption_norm.startswith(ctx_normalized + " "):
                            # Check if context is substantial (not just "figure 10:")
                            if len(ctx_normalized) > 30:
                                is_duplicate = True
                                break
                        
                        # Caption is substring of context (caption embedded in context)
                        if len(caption_norm) > 20 and caption_norm in ctx_normalized:
                            # Caption must be substantial portion of context
                            if len(caption_norm) / len(ctx_normalized) > 0.5:
                                is_duplicate = True
                                break
                        
                        # Context is substring of caption (context embedded in caption)
                        # This handles cases like "q5 Figure 10: ..." where context is prefix of caption
                        if len(ctx_normalized) > 20 and ctx_normalized in caption_norm:
                            # Context must be substantial portion of caption
                            if len(ctx_normalized) / len(caption_norm) > 0.5:
                                is_duplicate = True
                                break
                        
                        # Handle prefix differences: try removing short prefixes from context
                        # This catches cases like "q5 Figure 10: ..." vs "Figure 10: ..."
                        if len(ctx_normalized) > 30 and len(caption_norm) > 30:
                            # Try removing up to 30 chars from start of context to find caption start
                            for prefix_len in range(1, min(30, len(ctx_normalized) - 20)):
                                ctx_without_prefix = ctx_normalized[prefix_len:].lstrip()
                                if ctx_without_prefix and caption_norm.startswith(ctx_without_prefix):
                                    # Check if overlap is substantial (at least 70% of shorter string)
                                    overlap_len = len(ctx_without_prefix)
                                    min_str_len = min(len(ctx_normalized), len(caption_norm))
                                    if overlap_len / min_str_len > 0.7:
                                        is_duplicate = True
                                        break
                            if is_duplicate:
                                break
                
                if not is_duplicate:
                    # Find position of context in page text
                    norm_ctx = normalize_pdf_text(ctx)
                    char_start = page_normalized_text.find(norm_ctx)
                    char_end = char_start + len(norm_ctx) if char_start != -1 else -1
                    
                    # Store: (page_number, context_text, char_start, char_end) where page_number is 1-based
                    fig_mentions.setdefault(fig_no, []).append((page_idx + 1, ctx, char_start, char_end))
    
    # ==========================================================================
    # Step 3: Score with classifier
    # ==========================================================================
    
    all_fig_nos = set(list(fig_captions.keys()) + list(fig_mentions.keys()))
    
    for fig_no in all_fig_nos:
        passed = False
        evidence_list = []
        full_context = []
        
        # Check captions
        for page_idx, caption in fig_captions.get(fig_no, []):
            if text_clf is None:
                passed = True
                evidence_list.append(caption)
            elif text_clf.is_circuit(caption):
                passed = True
                evidence_list.append(caption)
        
        # Check mentions
        for page_idx, mention_ctx, char_start, char_end in fig_mentions.get(fig_no, []):
            if text_clf is None:
                passed = True
                evidence_list.append(mention_ctx)
            elif text_clf.is_circuit(mention_ctx):
                passed = True
                evidence_list.append(mention_ctx)
            full_context.append((page_idx, mention_ctx, char_start, char_end))
        
        if passed:
            fig_score[fig_no] = len(evidence_list)
            fig_evidence[fig_no] = evidence_list
            fig_full_context[fig_no] = full_context
    
    return fig_score, fig_evidence, fig_full_context


# =============================================================================
# Optional helper: page‑relative text positions for descriptions
# =============================================================================

def get_description_positions(
    doc: fitz.Document,
    descriptions: List[Tuple[int, str]],
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    Compute page‑relative (begin, end) character positions for descriptions.

    This helper does NOT change the main pipeline. It is intended for
    reporting / documentation where you need explicit text positions.

    We assume you pass in a list of descriptions where each item knows which
    page it belongs to:

        descriptions: List[Tuple[page_index, text]]

    For each description (page_idx, text):
        1) We build a canonical text string for that page:
               page_text = normalize_pdf_text(page.get_text(\"text\"))
        2) We normalize `text` the same way and search it inside `page_text`.
        3) If found at index `i`, the returned tuple is:
               ((page_idx, i), (page_idx, i + len(normalized_text)))
           meaning:
               - begin = (page_idx, i)
               - end   = (page_idx, i + len(normalized_text))
             where indices are 0‑based character offsets relative to that page.
        4) If not found, we return ((page_idx, -1), (page_idx, -1)) for that item.

    Return type:
        List[Tuple[Tuple[int, int], Tuple[int, int]]]
        i.e. list of ((page_no, char_start), (page_no, char_end)) tuples.
    """
    # Build normalized text per page once
    page_texts: List[str] = []
    for page_idx in range(len(doc)):
        page = doc[page_idx]
        raw = page.get_text("text") or ""
        page_texts.append(normalize_pdf_text(raw))

    positions: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

    for page_idx, desc_text in descriptions:
        if not (0 <= page_idx < len(page_texts)):
            positions.append(((page_idx, -1), (page_idx, -1)))
            continue

        page_text = page_texts[page_idx]
        norm_desc = normalize_pdf_text(desc_text)

        if not norm_desc:
            positions.append(((page_idx, -1), (page_idx, -1)))
            continue

        start = page_text.find(norm_desc)
        if start == -1:
            # Not found – caller can treat (-1, -1) as “no position”
            positions.append(((page_idx, -1), (page_idx, -1)))
        else:
            end = start + len(norm_desc)
            positions.append(((page_idx, start), (page_idx, end)))

    return positions

