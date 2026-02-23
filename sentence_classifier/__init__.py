"""
Sentence Classifier Package
===========================

Binary classifier for identifying quantum circuit structure descriptions.

This package provides tools to:
    - Train a classifier on labeled paragraphs
    - Score text for circuit-related content
    - Predict if text describes circuit structure

Modules:
    - config: Configuration constants and paths
    - model: Neural network architecture (Classifier, EmbeddingDataset)
    - train: Training loop and evaluation
    - scorer: Inference with CircuitParagraphScorer

Usage:
    # Training
    from sentence_classifier import train_classifier
    train_classifier(dataset_path="data/dataset.csv")
    
    # Inference
    from sentence_classifier import CircuitParagraphScorer
    scorer = CircuitParagraphScorer("models/circuit_text_classifier.pt")
    score = scorer.score("The circuit applies H gates followed by CNOT")
    print(f"Score: {score:.3f}")
"""

from .model import Classifier, EmbeddingDataset, weighted_bce
from .train import train_classifier
from .scorer import CircuitParagraphScorer

__version__ = "1.0.0"
__all__ = [
    "Classifier",
    "EmbeddingDataset",
    "weighted_bce",
    "train_classifier",
    "CircuitParagraphScorer",
]
