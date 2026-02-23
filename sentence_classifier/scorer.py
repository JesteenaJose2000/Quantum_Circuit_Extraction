"""
Inference module for Sentence Classifier.

Provides CircuitParagraphScorer for loading trained models
and scoring/predicting text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
from sentence_transformers import SentenceTransformer

from .model import Classifier
from .config import DEFAULT_CHECKPOINT, DEFAULT_THRESHOLD


class CircuitParagraphScorer:
    """
    Score paragraphs to determine if they describe quantum circuit structure.
    
    Loads a trained classifier and sentence encoder from a checkpoint file,
    then provides score() and predict() methods for inference.
    
    Args:
        ckpt_path: Path to the trained model checkpoint (.pt file)
        
    Attributes:
        device: Computing device (cuda or cpu)
        encoder: SentenceTransformer for text encoding
        clf: Trained Classifier network
        threshold: Classification threshold
        
    Example:
        >>> scorer = CircuitParagraphScorer("models/circuit_text_classifier.pt")
        >>> score = scorer.score("The circuit applies H gates followed by CNOT")
        >>> print(f"Score: {score:.3f}")
        Score: 0.923
        >>> prediction = scorer.predict("The circuit applies H gates followed by CNOT")
        >>> print(f"Is circuit description: {prediction}")
        Is circuit description: 1
    """
    
    def __init__(self, ckpt_path: Union[str, Path] = DEFAULT_CHECKPOINT):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load checkpoint
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        
        # Load encoder
        self.encoder = SentenceTransformer(
            ckpt["encoder_name"],
            device=self.device
        )
        
        # Load classifier
        self.clf = Classifier(ckpt["dim"]).to(self.device)
        self.clf.load_state_dict(ckpt["clf_state"])
        self.clf.eval()
        
        # Load threshold
        self.threshold = float(ckpt.get("threshold", DEFAULT_THRESHOLD))
    
    def score(self, paragraph: str) -> float:
        """
        Get the probability score for a paragraph being circuit-related.
        
        Args:
            paragraph: Input text to score
            
        Returns:
            Probability score in [0, 1] where higher = more likely circuit description
        """
        # Normalize whitespace
        text = " ".join(paragraph.strip().split())
        
        with torch.no_grad():
            emb = self.encoder.encode(text, convert_to_tensor=True)
            emb = emb.to(self.device)
            return float(self.clf(emb).item())
    
    def predict(self, paragraph: str) -> int:
        """
        Predict if a paragraph describes circuit structure.
        
        Args:
            paragraph: Input text to classify
            
        Returns:
            1 if the paragraph describes circuit structure, 0 otherwise
        """
        return 1 if self.score(paragraph) >= self.threshold else 0
    
    def score_batch(self, paragraphs: list) -> list:
        """
        Score multiple paragraphs at once (more efficient).
        
        Args:
            paragraphs: List of text strings
            
        Returns:
            List of probability scores
        """
        texts = [" ".join(p.strip().split()) for p in paragraphs]
        
        with torch.no_grad():
            emb = self.encoder.encode(texts, convert_to_tensor=True)
            emb = emb.to(self.device)
            scores = self.clf(emb)
            return scores.cpu().tolist()
