"""
Algorithm Extractor Package
===========================

Extract quantum algorithm/protocol names from figure captions using
a LoRA fine-tuned Flan-T5 model.

This package provides:
    - Dataset building from scientific figure captions
    - LoRA fine-tuning of Flan-T5 for name extraction
    - Inference to extract algorithm names from new data

Usage:
    # Build training dataset
    from algorithm_extractor import build_dataset
    build_dataset(output_train="train.jsonl", output_valid="valid.jsonl")
    
    # Train the model
    from algorithm_extractor import train_lora
    train_lora(train_file="train.jsonl", valid_file="valid.jsonl")
    
    # Extract algorithm names
    from algorithm_extractor import AlgorithmExtractor
    extractor = AlgorithmExtractor("lora_adapter")
    name = extractor.extract("Figure shows a QAOA circuit...")
"""

from .dataset import build_dataset
from .train import train_lora
from .inference import AlgorithmExtractor, process_csv

__version__ = "1.0.0"
__all__ = [
    "build_dataset",
    "train_lora",
    "AlgorithmExtractor",
    "process_csv",
]
