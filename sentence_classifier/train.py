"""
Training module for Sentence Classifier.

Provides train_classifier() function and CLI entry point.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    classification_report,
)

from .model import Classifier, EmbeddingDataset, weighted_bce
from .config import (
    ENCODER_NAME,
    LEARNING_RATE,
    BATCH_SIZE,
    NUM_EPOCHS,
    TEST_SIZE,
    RANDOM_SEED,
    DEFAULT_THRESHOLD,
    DEFAULT_DATASET,
    MODEL_DIR,
)


def train_classifier(
    dataset_path: str = None,
    output_dir: str = None,
    epochs: int = NUM_EPOCHS,
    threshold: float = DEFAULT_THRESHOLD,
    verbose: bool = True,
) -> dict:
    """
    Train the circuit paragraph classifier.
    
    Args:
        dataset_path: Path to CSV with 'label' and 'paragraph' columns
        output_dir: Directory to save the trained model
        epochs: Number of training epochs
        threshold: Classification threshold for evaluation
        verbose: Whether to print progress
        
    Returns:
        Dictionary with training results including metrics
    """
    # Set paths
    dataset_path = Path(dataset_path) if dataset_path else DEFAULT_DATASET
    output_dir = Path(output_dir) if output_dir else MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "circuit_text_classifier.pt"
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if verbose:
        print(f"Using device: {device}")
        print(f"Dataset: {dataset_path}")
        print(f"Output: {ckpt_path}")
        print()
    
    # Load data
    df = pd.read_csv(dataset_path)
    if verbose:
        print(f"Loaded {len(df)} samples")
        print(f"Label distribution:\n{df['label'].value_counts()}")
        print()
    
    # Split
    train_df, val_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["label"]
    )
    if verbose:
        print(f"Train: {len(train_df)}, Validation: {len(val_df)}")
    
    # Encode sentences
    if verbose:
        print(f"\nLoading encoder: {ENCODER_NAME}")
    encoder = SentenceTransformer(ENCODER_NAME, device=device)
    
    if verbose:
        print("Encoding training data...")
    X_train = encoder.encode(
        train_df["paragraph"].tolist(),
        convert_to_tensor=True,
        show_progress_bar=verbose
    ).to(device)
    y_train = torch.tensor(
        train_df["label"].values,
        dtype=torch.float32
    ).to(device)
    
    if verbose:
        print("Encoding validation data...")
    X_val = encoder.encode(
        val_df["paragraph"].tolist(),
        convert_to_tensor=True,
        show_progress_bar=verbose
    ).to(device)
    y_val = torch.tensor(
        val_df["label"].values,
        dtype=torch.float32
    ).to(device)
    
    embedding_dim = X_train.shape[1]
    if verbose:
        print(f"Embedding dimension: {embedding_dim}")
        print()
    
    # Create model
    clf = Classifier(embedding_dim).to(device)
    optimizer = torch.optim.AdamW(clf.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    train_loader = DataLoader(
        EmbeddingDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    if verbose:
        print("Training...")
    
    for epoch in range(epochs):
        clf.train()
        total_loss = 0.0
        
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = clf(xb)
            loss = weighted_bce(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Validation
        clf.eval()
        with torch.no_grad():
            val_probs = clf(X_val)
            val_pred = (val_probs >= threshold).float()
            val_acc = (val_pred == y_val).float().mean().item()
        
        if verbose:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1:2d}: loss={avg_loss:.4f}  val_acc@{threshold}={val_acc:.3f}")
    
    # Final evaluation
    clf.eval()
    with torch.no_grad():
        val_probs = clf(X_val)
    
    y_true = y_val.cpu().numpy().astype(int)
    y_prob = val_probs.cpu().numpy()
    y_pred_05 = (y_prob >= 0.5).astype(int)
    y_pred_thr = (y_prob >= threshold).astype(int)
    
    # Metrics at 0.5 threshold
    acc = accuracy_score(y_true, y_pred_05)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred_05, average="binary")
    ap = average_precision_score(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred_05)
    
    if verbose:
        print()
        print("=" * 50)
        print("Final Metrics (threshold=0.5):")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall: {rec:.4f}")
        print(f"  F1: {f1:.4f}")
        print(f"  Average Precision: {ap:.4f}")
        print(f"  ROC AUC: {auc:.4f}")
        print(f"  Confusion Matrix:\n{cm}")
        print()
        print(f"Metrics at threshold={threshold}:")
        print(confusion_matrix(y_true, y_pred_thr))
        print(classification_report(y_true, y_pred_thr, digits=3))
    
    # Save checkpoint
    torch.save({
        "encoder_name": ENCODER_NAME,
        "clf_state": clf.state_dict(),
        "dim": embedding_dim,
        "threshold": threshold,
    }, ckpt_path)
    
    if verbose:
        print(f"Saved: {ckpt_path}")
    
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "average_precision": ap,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "checkpoint_path": str(ckpt_path),
    }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train circuit paragraph classifier"
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path to training CSV"
    )
    parser.add_argument(
        "--output-dir",
        default=str(MODEL_DIR),
        help="Directory to save model"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Classification threshold"
    )
    
    args = parser.parse_args()
    
    train_classifier(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
