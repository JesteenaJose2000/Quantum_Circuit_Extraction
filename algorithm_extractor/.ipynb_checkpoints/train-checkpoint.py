"""
Training module for Algorithm Extractor.

LoRA fine-tuning of Flan-T5 for quantum algorithm name extraction.
"""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType

from .config import (
    BASE_MODEL,
    LORA_R,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_TARGET_MODULES,
    BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    NUM_EPOCHS,
    LEARNING_RATE,
    MAX_INPUT_LENGTH,
    MAX_OUTPUT_LENGTH,
    DEFAULT_TRAIN_FILE,
    DEFAULT_VALID_FILE,
    DEFAULT_ADAPTER_DIR,
)


def train_lora(
    train_file: str = None,
    valid_file: str = None,
    output_dir: str = None,
    base_model: str = BASE_MODEL,
    epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    use_fp16: bool = False,
) -> str:
    """
    Fine-tune Flan-T5 with LoRA for algorithm name extraction.
    
    Args:
        train_file: Path to training JSONL file
        valid_file: Path to validation JSONL file
        output_dir: Directory to save the adapter
        base_model: Base model name (default: google/flan-t5-base)
        epochs: Number of training epochs
        learning_rate: Learning rate
        use_fp16: Whether to use FP16 training
        
    Returns:
        Path to saved adapter directory
    """
    train_file = Path(train_file) if train_file else DEFAULT_TRAIN_FILE
    valid_file = Path(valid_file) if valid_file else DEFAULT_VALID_FILE
    output_dir = Path(output_dir) if output_dir else DEFAULT_ADAPTER_DIR
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Base model: {base_model}")
    
    # Load tokenizer and model
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model).to(device).eval()
    
    # Configure LoRA
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load dataset
    print(f"Loading dataset from {train_file} and {valid_file}")
    ds = load_dataset("json", data_files={
        "train": str(train_file),
        "valid": str(valid_file)
    })
    
    def preprocess(example):
        """Tokenize input and target."""
        x = tokenizer(
            example["input"],
            truncation=True,
            max_length=MAX_INPUT_LENGTH
        )
        y = tokenizer(
            example["target"],
            truncation=True,
            max_length=MAX_OUTPUT_LENGTH
        )
        x["labels"] = y["input_ids"]
        return x
    
    ds = ds.map(preprocess, remove_columns=ds["train"].column_names)
    
    # Data collator
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir.parent / "lora_algo_extractor"),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=False,
        fp16=use_fp16,
        report_to="none",
        remove_unused_columns=False,
    )
    
    model.config.use_cache = False
    
    # Create trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        data_collator=collator,
        tokenizer=tokenizer,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save adapter
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    print(f"\nSaved adapter to: {output_dir}")
    return str(output_dir)


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train LoRA adapter for algorithm extraction")
    parser.add_argument("--train-file", default=str(DEFAULT_TRAIN_FILE))
    parser.add_argument("--valid-file", default=str(DEFAULT_VALID_FILE))
    parser.add_argument("--output-dir", default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--fp16", action="store_true")
    
    args = parser.parse_args()
    
    train_lora(
        train_file=args.train_file,
        valid_file=args.valid_file,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        use_fp16=args.fp16,
    )


if __name__ == "__main__":
    main()
