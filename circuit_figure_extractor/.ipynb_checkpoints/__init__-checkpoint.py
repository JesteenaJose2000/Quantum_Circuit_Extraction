"""
Circuit Figure Extractor
========================

A tool for extracting circuit diagram figures from arXiv PDFs using
a trained text classifier to identify circuit-related content.

Main modules:
    - classifier: Neural network classifier for circuit text detection
    - pdf_utils: PDF processing utilities (download, text extraction)
    - figure_extraction: Figure detection and cropping from PDFs
    - main: Batch processing and CLI entry point

Usage:
    from circuit_figure_extractor import run_batch
    
    run_batch(
        paperlist="paperlist.txt",
        max_pdfs=30,
        text_model_path="models/circuit_text_classifier.pt"
    )
"""

from .main import run_batch, process_arxiv
from .classifier import CircuitTextClassifier, get_text_classifier
from .figure_extraction import extract_figures_from_pdf
from .circuit_verifier import verify_circuit_image

__version__ = "1.0.0"
__all__ = [
    "run_batch",
    "process_arxiv", 
    "CircuitTextClassifier",
    "get_text_classifier",
    "extract_figures_from_pdf",
    "verify_circuit_image",
]
