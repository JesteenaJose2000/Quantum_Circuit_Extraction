"""
Configuration settings for Circuit Figure Extractor.

This module contains all configuration constants, paths, and regex patterns
used throughout the application.
"""

from __future__ import annotations

import re
from pathlib import Path

# =============================================================================
# Directory Configuration
# =============================================================================

PROJECT_ROOT = Path(".").resolve()
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
OUT_DIR = PROJECT_ROOT / "outputs" / "images_30"
CSV_OUT = PROJECT_ROOT / "outputs" / "stage2_mentions_first.csv"

# Create directories if they don't exist
PDF_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# HTTP Configuration
# =============================================================================

USER_AGENT = "Mozilla/5.0 (circuit-figure-extractor/1.0)"
REQUEST_TIMEOUT = 90  # seconds
DEFAULT_DOWNLOAD_DELAY = 3.0  # seconds between requests

# =============================================================================
# Regex Patterns
# =============================================================================

# Pattern to match figure captions: "Figure 1", "Fig. 2", etc.
CAPTION_START_RE = re.compile(
    r"^\s*(?:Fig\.|Figure)\s*(\d+)",
    re.IGNORECASE
)

# Pattern to match figure mentions in text: "Fig. 1", "Figure 2", "Figs. 3"
MENTION_RE = re.compile(
    r"\b(?:Fig\.|Figure|Figs\.)\s*(\d{1,3})",
    re.IGNORECASE
)

# =============================================================================
# Figure Extraction Parameters
# =============================================================================

# Minimum area (in points²) for vector clusters to be considered
MIN_CLUSTER_AREA = 2000.0

# Maximum vertical distance (points) to search for figures above caption
MAX_VERTICAL_DISTANCE = 350.0

# Minimum figure dimensions (points) - smaller figures are skipped
MIN_FIGURE_WIDTH = 10.0
MIN_FIGURE_HEIGHT = 10.0

# Minimum embedded image size (bytes) - smaller images are considered invalid
MIN_IMAGE_BYTES = 500

# Margin (points) to add around cropped figures
CROP_MARGIN = 8.0

# Zoom factor for rendering page crops
CROP_ZOOM = 2.2

# Threshold for detecting black/white (empty) images
BLACK_WHITE_THRESHOLD = 0.97

# Minimum text length to consider a block as "text" (not figure label)
MIN_TEXT_BLOCK_LENGTH = 20
