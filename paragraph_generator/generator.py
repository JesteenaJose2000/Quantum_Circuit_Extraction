"""
Paragraph Generator Module.

Generate synthetic positive (circuit-related) and negative (non-circuit)
paragraphs for training a text classifier.

Usage:
    from paragraph_generator import generate_dataset
    generate_dataset("data/dataset.csv", n_positives=600, n_negatives=600)
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from .templates import (
    POSITIVE_GATE_TEMPLATES,
    POSITIVE_FIGURE_TEMPLATES,
    NEGATIVE_TEMPLATES,
    G1_OPS,
    G2_OPS,
    G3P_OPS,
    LAYERS,
    POSITIVE_SLOTS,
    NEGATIVE_SLOTS,
    POS_MUST_HAVE,
    BAD_QUANTUM_CIRCUIT,
    HARD_EXAMPLES,
)


# =============================================================================
# Positive Generation
# =============================================================================

def generate_gate_positives(n: int = 200, seed: int = 42) -> List[str]:
    """
    Generate positive examples from gate-based templates.
    
    Uses combinatorial expansion of g1, g2, g3p gates and layer counts.
    
    Args:
        n: Number of examples to generate
        seed: Random seed
        
    Returns:
        List of positive paragraph strings
    """
    random.seed(seed)
    
    all_positives = []
    
    for tpl in POSITIVE_GATE_TEMPLATES:
        if "{g3p}" in tpl:
            for g1, g2, g3p, layers in itertools.product(G1_OPS, G2_OPS, G3P_OPS, LAYERS):
                all_positives.append(tpl.format(g1=g1, g2=g2, g3p=g3p, layers=layers))
        else:
            for g1, g2, layers in itertools.product(G1_OPS, G2_OPS, LAYERS):
                all_positives.append(tpl.format(g1=g1, g2=g2, layers=layers))
    
    # Sample down to requested number
    if len(all_positives) > n:
        all_positives = random.sample(all_positives, n)
    
    return all_positives


def generate_figure_positives(n: int = 400, seed: int = 42) -> List[str]:
    """
    Generate positive examples from figure-based templates.
    
    Fills templates with random slot values and filters to ensure
    circuit-related keywords are present.
    
    Args:
        n: Number of examples to generate
        seed: Random seed
        
    Returns:
        List of positive paragraph strings
    """
    rng = random.Random(seed)
    out = set()
    max_tries = n * 300
    
    for _ in range(max_tries):
        tpl = rng.choice(POSITIVE_FIGURE_TEMPLATES)
        
        # Build dict with random slot values
        fill = {k: rng.choice(v) for k, v in POSITIVE_SLOTS.items()}
        
        # Derived slot for "q0–q{q_minus_1}"
        fill["q_minus_1"] = max(1, int(fill["q"]) - 1)
        
        try:
            s = tpl.format(**fill)
        except KeyError:
            continue
        
        # Ensure it contains circuit-like keywords
        if not POS_MUST_HAVE.search(s):
            continue
        
        out.add(s)
        if len(out) >= n:
            break
    
    return list(out)


def generate_positives(n: int = 600, seed: int = 42) -> List[str]:
    """
    Generate positive (circuit-related) paragraphs.
    
    Combines gate-based and figure-based templates.
    
    Args:
        n: Total number of positive examples
        seed: Random seed
        
    Returns:
        List of positive paragraph strings
    """
    random.seed(seed)
    
    # Split allocation between template types
    n_gate = n // 3
    n_figure = n - n_gate
    
    gate_positives = generate_gate_positives(n_gate, seed)
    figure_positives = generate_figure_positives(n_figure, seed + 1)
    
    positives = gate_positives + figure_positives
    random.shuffle(positives)
    
    return positives[:n]


# =============================================================================
# Negative Generation
# =============================================================================

def generate_negatives(n: int = 600, seed: int = 42) -> List[str]:
    """
    Generate negative (non-circuit) paragraphs.
    
    Uses templates for plots, tables, hardware, measurements, etc.
    Filters out any that accidentally contain circuit keywords.
    
    Args:
        n: Number of examples to generate
        seed: Random seed
        
    Returns:
        List of negative paragraph strings
    """
    rng = random.Random(seed)
    out = set()
    max_tries = n * 200
    
    for _ in range(max_tries):
        tpl = rng.choice(NEGATIVE_TEMPLATES)
        
        try:
            s = tpl.format(**{k: rng.choice(v) for k, v in NEGATIVE_SLOTS.items()})
        except KeyError:
            continue
        
        # Avoid accidental circuit-word leakage
        if BAD_QUANTUM_CIRCUIT.search(s):
            continue
        
        out.add(s)
        if len(out) >= n:
            break
    
    result = list(out)
    rng.shuffle(result)
    return result


# =============================================================================
# Dataset Generation
# =============================================================================

def generate_dataset(
    output_path: str = "data/sentence_classifier_dataset.csv",
    n_positives: int = 600,
    n_negatives: int = 600,
    seed: int = 42,
    include_hard_examples: bool = True,
) -> pd.DataFrame:
    """
    Generate and save a complete training dataset.
    
    Creates balanced positive/negative examples for training a
    quantum circuit text classifier.
    
    Args:
        output_path: Path to save the CSV file
        n_positives: Number of positive examples
        n_negatives: Number of negative examples
        seed: Random seed for reproducibility
        include_hard_examples: Whether to include manually curated hard examples
        
    Returns:
        DataFrame with columns: label, paragraph
        
    Output file columns:
        - label: 1 for circuit-related, 0 for non-circuit
        - paragraph: The generated text
    """
    random.seed(seed)
    
    print(f"Generating {n_positives} positive examples...")
    positives = generate_positives(n_positives, seed)
    
    print(f"Generating {n_negatives} negative examples...")
    negatives = generate_negatives(n_negatives, seed)
    
    # Build dataframe
    rows = (
        [(1, p) for p in positives] +
        [(0, n) for n in negatives]
    )
    
    df = pd.DataFrame(rows, columns=["label", "paragraph"])
    
    # Add hard examples
    if include_hard_examples:
        print(f"Adding {len(HARD_EXAMPLES)} hard examples...")
        extra_df = pd.DataFrame(HARD_EXAMPLES, columns=["label", "paragraph"])
        df = pd.concat([df, extra_df], ignore_index=True)
    
    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    
    print(f"\nDataset saved to: {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    return df


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Command-line interface for dataset generation."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate training data for quantum circuit text classifier"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/sentence_classifier_dataset.csv",
        help="Output CSV path"
    )
    parser.add_argument(
        "--n-positives",
        type=int,
        default=600,
        help="Number of positive examples"
    )
    parser.add_argument(
        "--n-negatives",
        type=int,
        default=600,
        help="Number of negative examples"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--no-hard-examples",
        action="store_true",
        help="Exclude manually curated hard examples"
    )
    
    args = parser.parse_args()
    
    generate_dataset(
        output_path=args.output,
        n_positives=args.n_positives,
        n_negatives=args.n_negatives,
        seed=args.seed,
        include_hard_examples=not args.no_hard_examples,
    )


if __name__ == "__main__":
    main()
