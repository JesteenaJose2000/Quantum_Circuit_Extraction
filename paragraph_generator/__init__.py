"""
Paragraph Generator Package
===========================

Generate synthetic training data for quantum circuit text classification.

This package creates positive (circuit-related) and negative (non-circuit)
paragraph examples for training a sentence classifier.

Usage:
    from paragraph_generator import generate_dataset
    
    # Generate and save dataset
    generate_dataset(output_path="data/dataset.csv", n_positives=600, n_negatives=600)
"""

from .generator import generate_dataset, generate_positives, generate_negatives

__version__ = "1.0.0"
__all__ = [
    "generate_dataset",
    "generate_positives",
    "generate_negatives",
]
