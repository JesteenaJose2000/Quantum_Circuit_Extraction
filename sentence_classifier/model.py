"""
Model definitions for Sentence Classifier.

Contains:
    - EmbeddingDataset: PyTorch dataset for pre-computed embeddings
    - Classifier: Binary classification network
    - weighted_bce: Weighted binary cross-entropy loss for imbalanced data
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import Dataset

from .config import HIDDEN_DIM, DROPOUT


class EmbeddingDataset(Dataset):
    """
    PyTorch Dataset for pre-computed sentence embeddings.
    
    Args:
        X: Tensor of embeddings (N x embedding_dim)
        y: Tensor of labels (N,)
    """
    
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X
        self.y = y
    
    def __len__(self) -> int:
        return len(self.y)
    
    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class Classifier(nn.Module):
    """
    Binary classifier network for sentence embeddings.
    
    Architecture:
        Linear(dim -> hidden) -> ReLU -> Dropout -> Linear(hidden -> 1) -> Sigmoid
    
    Args:
        dim: Input embedding dimension (e.g., 384 for MiniLM)
        hidden_dim: Hidden layer dimension (default: 256)
        dropout: Dropout rate (default: 0.2)
    
    Example:
        >>> clf = Classifier(384)
        >>> embeddings = torch.randn(32, 384)
        >>> probs = clf(embeddings)  # shape: (32,)
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = DROPOUT
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input embeddings (batch_size x dim)
            
        Returns:
            Probabilities (batch_size,) in range [0, 1]
        """
        return torch.sigmoid(self.net(x)).squeeze(-1)


def weighted_bce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Weighted binary cross-entropy loss to handle class imbalance.
    
    Automatically computes positive class weight based on class distribution.
    
    Args:
        pred: Predicted probabilities (batch_size,)
        target: Ground truth labels (batch_size,)
        
    Returns:
        Scalar loss value
    """
    pos = target.sum().item()
    neg = len(target) - pos
    pos_weight = (neg / max(pos, 1.0)) if pos > 0 else 1.0
    
    w = torch.ones_like(target)
    w[target > 0.5] = pos_weight
    
    loss = -(w * (
        target * torch.log(pred + 1e-8) +
        (1 - target) * torch.log(1 - pred + 1e-8)
    )).mean()
    
    return loss
