"""
Circuit Text Classifier Module.

This module provides a neural network classifier for detecting whether
text content is related to quantum circuits. It uses a pre-trained
sentence transformer (MiniLM) for encoding text and a trained classifier
head for binary classification.

Classes:
    Classifier: PyTorch neural network for binary classification
    CircuitTextClassifier: High-level wrapper for circuit text classification

Functions:
    get_text_classifier: Factory function to get/create classifier instance
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

# =============================================================================
# Optional Dependencies
# =============================================================================

try:
    import torch
    import torch.nn as nn
    from sentence_transformers import SentenceTransformer
    HAS_TEXT_MODEL = True
except ImportError:
    HAS_TEXT_MODEL = False
    torch = None
    nn = None
    SentenceTransformer = None


# =============================================================================
# Classifier Neural Network
# =============================================================================

if HAS_TEXT_MODEL:
    class Classifier(nn.Module):
        """
        Simple feed-forward neural network for binary classification.
        
        Architecture:
            Linear(dim, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 1) -> Sigmoid
        
        Args:
            dim: Input dimension (sentence embedding size)
        """
        
        def __init__(self, dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Forward pass through the classifier.
            
            Args:
                x: Input tensor of shape (batch_size, dim) or (dim,)
                
            Returns:
                Tensor of shape (batch_size, 1) or (1,) with sigmoid probabilities
            """
            return torch.sigmoid(self.net(x))
else:
    Classifier = None


# =============================================================================
# Circuit Text Classifier
# =============================================================================

class CircuitTextClassifier:
    """
    High-level classifier for detecting circuit-related text content.
    
    This classifier uses a pre-trained sentence transformer (e.g., MiniLM)
    to encode text into embeddings, then applies a trained classifier head
    to predict whether the text describes a quantum circuit.
    
    Attributes:
        device: PyTorch device (cuda/cpu)
        encoder: SentenceTransformer model for text encoding
        clf: Classifier neural network
        threshold: Classification threshold (default from checkpoint)
    
    Example:
        >>> classifier = CircuitTextClassifier("models/circuit_classifier.pt")
        >>> score = classifier.score("Figure 1 shows a quantum circuit with CNOT gates")
        >>> is_circuit = classifier.is_circuit("The circuit implements Grover's algorithm")
    """
    
    def __init__(self, ckpt_path: Path, device: str = "cuda"):
        """
        Initialize the classifier from a checkpoint file.
        
        Args:
            ckpt_path: Path to the trained classifier checkpoint (.pt file)
            device: Device to run on ("cuda" or "cpu", auto-detects availability)
            
        Raises:
            RuntimeError: If PyTorch or sentence-transformers not installed
            FileNotFoundError: If checkpoint file doesn't exist
        """
        if not HAS_TEXT_MODEL:
            raise RuntimeError(
                "PyTorch and sentence-transformers are required. "
                "Install with: pip install torch sentence-transformers"
            )
        
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # Load checkpoint
        ckpt = torch.load(ckpt_path, map_location=self.device)
        
        # Initialize sentence encoder
        self.encoder = SentenceTransformer(
            ckpt["encoder_name"],
            device=self.device
        )
        
        # Get embedding dimension
        dim = ckpt.get("dim", self.encoder.get_sentence_embedding_dimension())
        
        # Initialize and load classifier
        self.clf = Classifier(dim).to(self.device)
        self.clf.load_state_dict(ckpt["clf_state"])
        self.clf.eval()
        
        # Load threshold
        self.threshold = float(ckpt["threshold"])
    
    def score(self, text: str) -> float:
        """
        Compute the circuit probability score for a text.
        
        Args:
            text: Input text to classify
            
        Returns:
            Float between 0 and 1 indicating circuit probability
        """
        # Normalize whitespace
        text = " ".join(text.strip().split())
        if not text:
            return 0.0
        
        with torch.no_grad():
            emb = self.encoder.encode(
                text,
                convert_to_tensor=True
            ).to(self.device)
            return float(self.clf(emb).item())
    
    def is_circuit(self, text: str) -> bool:
        """
        Determine if text describes a circuit diagram.
        
        Args:
            text: Input text to classify
            
        Returns:
            True if the text is classified as circuit-related
        """
        return self.score(text) >= self.threshold


# =============================================================================
# Classifier Factory (Singleton Pattern)
# =============================================================================

_CLASSIFIER: Optional[CircuitTextClassifier] = None


def get_text_classifier(model_path: Optional[Path]) -> Optional[CircuitTextClassifier]:
    """
    Get or create a CircuitTextClassifier instance (singleton pattern).
    
    This function caches the classifier to avoid reloading for multiple calls.
    Returns None if the model cannot be loaded (missing dependencies or file).
    
    Args:
        model_path: Path to the classifier checkpoint file
        
    Returns:
        CircuitTextClassifier instance, or None if unavailable
        
    Example:
        >>> clf = get_text_classifier(Path("models/circuit_classifier.pt"))
        >>> if clf:
        ...     print(clf.score("quantum circuit diagram"))
    """
    global _CLASSIFIER
    
    if _CLASSIFIER is not None:
        return _CLASSIFIER
    
    if not HAS_TEXT_MODEL:
        return None
    
    if model_path is None or not model_path.exists():
        return None
    
    _CLASSIFIER = CircuitTextClassifier(model_path)
    return _CLASSIFIER
