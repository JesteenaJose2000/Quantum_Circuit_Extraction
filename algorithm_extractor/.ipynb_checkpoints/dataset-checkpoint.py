"""
Dataset building module for Algorithm Extractor.

Builds training data from scientific figure captions dataset.
"""

from __future__ import annotations

import itertools
import json
import random
import re
from pathlib import Path
from typing import Optional

from .config import (
    DATASET_NAME,
    VALID_FRACTION,
    MAX_SAMPLES,
    MIN_EVIDENCE_CHARS,
    QUANTUM_FILTER,
    PATTERNS,
    BAD_PREFIX,
    PROMPT_TEMPLATE,
    DEFAULT_TRAIN_FILE,
    DEFAULT_VALID_FILE,
)


def normalize_space(s: str) -> str:
    """Normalize whitespace in text."""
    s = s.replace("-\n", "")
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def pick_text_field(example: dict, keys: list) -> str:
    """Pick the first non-empty text field from a list of keys."""
    for k in keys:
        if k in example and example[k]:
            return str(example[k])
    return ""


def is_good_label(label: str) -> bool:
    """Check if a label is valid (not too generic)."""
    if not label:
        return False
    if BAD_PREFIX.match(label):
        return False
    if label.lower() in {"algorithm", "protocol", "ansatz", "code"}:
        return False
    
    # Require some "name-ish" signal
    has_acronym = re.search(r"\b[A-Z]{2,}\b", label) is not None
    has_capital = re.search(r"\b[A-Z][a-z]+\b", label) is not None
    return has_acronym or has_capital


def extract_label(evidence: str) -> Optional[str]:
    """
    Extract algorithm/protocol name from evidence text.
    
    Returns the longest reasonable match, or None if not found.
    """
    candidates = []
    
    for pat in PATTERNS:
        for m in pat.finditer(evidence):
            if m.lastindex and m.lastindex >= 2 and m.group(2).lower() in {"algorithm", "protocol", "ansatz", "code"}:
                name = normalize_space(m.group(1))
                if len(name) < 3:
                    continue
                candidates.append(f"{name} {m.group(2).lower()}")
            else:
                candidates.append(normalize_space(m.group(0)))
    
    # Clean and rank
    candidates = [c.strip(" .,:;") for c in candidates if c]
    candidates = [c for c in candidates if 3 <= len(c) <= 80]
    
    if not candidates:
        return None
    
    # Prefer longer names with keywords
    candidates.sort(
        key=lambda c: (
            len(c),
            sum(w in c.lower() for w in ["algorithm", "ansatz", "protocol", "code"])
        ),
        reverse=True
    )
    
    return candidates[0]


def build_prompt(evidence: str) -> str:
    """Build the prompt for the model."""
    return PROMPT_TEMPLATE.format(evidence=evidence)


def build_dataset(
    output_train: str = None,
    output_valid: str = None,
    max_samples: int = MAX_SAMPLES,
    valid_fraction: float = VALID_FRACTION,
    seed: int = 42,
) -> dict:
    """
    Build training dataset from scientific figures dataset.
    
    Downloads and processes the mawadalla/scientific-figures-captions-context
    dataset to create training examples for algorithm name extraction.
    
    Args:
        output_train: Path for training JSONL file
        output_valid: Path for validation JSONL file
        max_samples: Maximum samples to process
        valid_fraction: Fraction of data for validation
        seed: Random seed
        
    Returns:
        Dict with 'train_count' and 'valid_count'
    """
    from datasets import load_dataset
    
    random.seed(seed)
    
    output_train = Path(output_train) if output_train else DEFAULT_TRAIN_FILE
    output_valid = Path(output_valid) if output_valid else DEFAULT_VALID_FILE
    
    print(f"Loading dataset: {DATASET_NAME}")
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    
    records = []
    processed = 0
    
    print("Processing examples...")
    for ex in itertools.islice(ds, max_samples):
        processed += 1
        if processed % 10000 == 0:
            print(f"  Processed {processed}, found {len(records)} records")
        
        caption = normalize_space(pick_text_field(ex, ["caption", "fig_caption", "figure_caption"]))
        context = normalize_space(pick_text_field(ex, ["context", "fig_context", "figure_context", "mention_context"]))
        
        if not caption and not context:
            continue
        
        evidence = normalize_space(" ".join([caption, context]))
        
        if len(evidence) < MIN_EVIDENCE_CHARS:
            continue
        if not QUANTUM_FILTER.search(evidence):
            continue
        
        label = extract_label(evidence)
        if not is_good_label(label):
            continue
        if not label:
            continue
        
        records.append({
            "input": build_prompt(evidence),
            "target": label
        })
    
    random.shuffle(records)
    
    n_valid = max(1, int(len(records) * valid_fraction))
    valid = records[:n_valid]
    train = records[n_valid:]
    
    # Save files
    with open(output_train, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    with open(output_valid, "w", encoding="utf-8") as f:
        for r in valid:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    
    print(f"\nSaved {len(train)} train + {len(valid)} valid")
    print(f"  Train: {output_train}")
    print(f"  Valid: {output_valid}")
    
    if train:
        print(f"\nExample:")
        print(f"  Target: {train[0]['target']}")
        print(f"  Input: {train[0]['input'][:200]}...")
    
    return {
        "train_count": len(train),
        "valid_count": len(valid),
    }


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build algorithm extraction dataset")
    parser.add_argument("--output-train", default=str(DEFAULT_TRAIN_FILE))
    parser.add_argument("--output-valid", default=str(DEFAULT_VALID_FILE))
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    build_dataset(
        output_train=args.output_train,
        output_valid=args.output_valid,
        max_samples=args.max_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
