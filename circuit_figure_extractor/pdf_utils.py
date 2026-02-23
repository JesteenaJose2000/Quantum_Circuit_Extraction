"""
PDF Utility Functions.

This module provides utilities for:
    - Downloading PDFs from arXiv
    - Extracting and normalizing text from PDFs
    - Sentence splitting with spaCy or regex fallback
    - Column-aware text processing

Functions:
    download_arxiv_pdf: Download PDF from arXiv by ID
    normalize_pdf_text: Clean and normalize text extracted from PDFs
    split_sentences: Split text into sentences
    get_sentencizer: Get/create spaCy sentencizer instance
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Optional

import requests

from .config import (
    PDF_DIR,
    USER_AGENT,
    REQUEST_TIMEOUT,
    DEFAULT_DOWNLOAD_DELAY,
)

# =============================================================================
# Optional Dependencies
# =============================================================================

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False
    spacy = None


# =============================================================================
# Sentencizer (Singleton Pattern)
# =============================================================================

_NLP = None


def get_sentencizer():
    """
    Get or create a spaCy sentencizer instance.
    
    Uses a blank English model with only the sentencizer pipe for efficiency.
    Falls back to None if spaCy is not installed.
    
    Returns:
        spaCy Language object with sentencizer, or None
    """
    global _NLP
    
    if _NLP is not None:
        return _NLP

    if not HAS_SPACY:
        return None
    
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    _NLP = nlp
    return _NLP


# =============================================================================
# Text Processing Functions
# =============================================================================

def normalize_pdf_text(text: str) -> str:
    """
    Normalize text extracted from PDFs.
    
    Performs the following transformations:
        1. Joins hyphenated line breaks: "Fig-\\nure" -> "Figure"
        2. Converts remaining newlines to spaces
        3. Collapses multiple whitespace to single space
        4. Strips leading/trailing whitespace
    
    Args:
        text: Raw text extracted from PDF
        
    Returns:
        Cleaned and normalized text string
        
    Example:
        >>> normalize_pdf_text("quan-\\ntum circuit\\n\\ndiagram")
        'quantum circuit diagram'
    """
    if not text:
        return ""
    
    # Join hyphenated line breaks
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    
    # Convert newlines to spaces
    text = re.sub(r"\s*\n\s*", " ", text)
    
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences.
    
    Uses spaCy sentencizer if available, otherwise falls back to
    regex-based splitting on sentence-ending punctuation.
    
    Args:
        text: Text to split into sentences
        
    Returns:
        List of sentence strings (empty sentences filtered out)
        
    Example:
        >>> split_sentences("Hello world. How are you? I'm fine!")
        ['Hello world.', 'How are you?', "I'm fine!"]
    """
    if not text:
        return []
    
    nlp = get_sentencizer()
    
    if nlp is None:
        # Fallback: split on sentence-ending punctuation
        return [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    
    return [s.text.strip() for s in nlp(text).sents if s.text.strip()]


# =============================================================================
# PDF Download Functions
# =============================================================================

def download_arxiv_pdf(
    arxiv_id: str,
    delay: float = DEFAULT_DOWNLOAD_DELAY,
    output_dir: Optional[Path] = None
) -> Path:
    """
    Download a PDF from arXiv.
    
    Downloads the PDF for the given arXiv ID to the specified directory.
    If the file already exists, skips the download and returns the path.
    Includes a configurable delay to respect arXiv rate limits.
    
    Args:
        arxiv_id: arXiv paper ID (e.g., "2401.12345")
        delay: Seconds to wait before downloading (rate limiting)
        output_dir: Directory to save PDFs (defaults to config.PDF_DIR)
        
    Returns:
        Path to the downloaded PDF file
        
    Raises:
        requests.HTTPError: If download fails
        requests.Timeout: If request times out
        
    Example:
        >>> pdf_path = download_arxiv_pdf("2401.12345")
        >>> print(pdf_path)
        PosixPath('data/pdfs/2401.12345.pdf')
    """
    if output_dir is None:
        output_dir = PDF_DIR
    
    pdf_path = output_dir / f"{arxiv_id}.pdf"
    
    # Skip if already downloaded
    if pdf_path.exists():
        return pdf_path
    
    # Rate limiting
    time.sleep(delay)
    
    # Download from arXiv
    url = f"https://export.arxiv.org/pdf/{arxiv_id}"
    response = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    
    # Save PDF
    pdf_path.write_bytes(response.content)
    
    return pdf_path
