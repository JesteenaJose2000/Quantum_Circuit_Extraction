"""
Inference module for Algorithm Extractor.

Extract quantum algorithm names using the trained LoRA adapter.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import List, Optional, Union

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

from .config import BASE_MODEL, DEFAULT_ADAPTER_DIR, PROMPT_TEMPLATE


def normalize_text(s: str) -> str:
    """Normalize whitespace in text."""
    s = (s or "").replace("-\n", "").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_json_list(x) -> List[str]:
    """Parse a value that might be a JSON list string."""
    if not x:
        return []
    x = str(x).strip()
    if not x or x == "nan":
        return []
    try:
        v = json.loads(x)
        if isinstance(v, list):
            return [str(t) for t in v]
    except Exception:
        pass
    return [x]


class AlgorithmExtractor:
    """
    Extract quantum algorithm/protocol names from text.
    
    Uses a LoRA-finetuned Flan-T5 model to extract algorithm names
    from figure captions and context.
    
    Args:
        adapter_dir: Path to the LoRA adapter directory
        base_model: Base model name (default: google/flan-t5-base)
        
    Example:
        >>> extractor = AlgorithmExtractor("lora_adapter")
        >>> name = extractor.extract("Figure shows a QAOA circuit for MaxCut")
        >>> print(name)
        QAOA
    """
    
    def __init__(
        self,
        adapter_dir: Union[str, Path] = DEFAULT_ADAPTER_DIR,
        base_model: str = BASE_MODEL,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForSeq2SeqLM.from_pretrained(base_model).to(self.device).eval()
        self.model = PeftModel.from_pretrained(base, str(adapter_dir)).to(self.device).eval()
        print("Model loaded.")
    
    def build_prompt(self, evidence: str) -> str:
        """Build the extraction prompt."""
        return PROMPT_TEMPLATE.format(evidence=evidence)
    
    def extract(
        self,
        evidence: str,
        max_new_tokens: int = 24,
        num_beams: int = 4,
    ) -> str:
        """
        Extract algorithm name from evidence text.
        
        Args:
            evidence: Text containing caption and/or context
            max_new_tokens: Maximum tokens to generate
            num_beams: Number of beams for beam search
            
        Returns:
            Extracted algorithm name, or "unknown" if not found
        """
        prompt = self.build_prompt(evidence)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True
            )
        
        result = normalize_text(
            self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        )
        
        return result if result else "unknown"
    
    def extract_from_caption_context(
        self,
        caption: str,
        context: str = "",
    ) -> str:
        """
        Extract algorithm name from caption and context.
        
        Args:
            caption: Figure caption
            context: Mention context (optional)
            
        Returns:
            Extracted algorithm name
        """
        evidence = normalize_text("\n".join([
            f"CAPTION: {normalize_text(caption)}",
            f"CONTEXT: {normalize_text(context)}",
        ]))
        return self.extract(evidence)


def process_csv(
    input_csv: str,
    output_csv: str,
    adapter_dir: str = None,
    caption_col: str = "caption",
    context_col: str = "mention_contexts_json",
) -> None:
    """
    Process a CSV file and add algorithm name column.
    
    Args:
        input_csv: Path to input CSV
        output_csv: Path to output CSV
        adapter_dir: Path to LoRA adapter (default: lora_adapter)
        caption_col: Name of caption column
        context_col: Name of context column (can be JSON list)
    """
    adapter_dir = Path(adapter_dir) if adapter_dir else DEFAULT_ADAPTER_DIR
    
    extractor = AlgorithmExtractor(adapter_dir)
    
    input_csv = Path(input_csv)
    output_csv = Path(output_csv)
    
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        out_fields = fields + [c for c in ["algorithm_name"] if c not in fields]
        
        with open(output_csv, "w", newline="", encoding="utf-8") as g:
            writer = csv.DictWriter(g, fieldnames=out_fields)
            writer.writeheader()
            
            for i, row in enumerate(reader):
                caption = normalize_text(row.get(caption_col, ""))
                ctx = " ".join(parse_json_list(row.get(context_col, "")))
                
                evidence = normalize_text("\n".join([
                    f"CAPTION: {caption}",
                    f"CONTEXT: {ctx}",
                ]))
                
                row["algorithm_name"] = extractor.extract(evidence)
                writer.writerow(row)
                
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1} rows")
    
    print(f"Wrote: {output_csv}")


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract algorithm names from CSV")
    parser.add_argument("--input-csv", required=True, help="Input CSV path")
    parser.add_argument("--output-csv", required=True, help="Output CSV path")
    parser.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--caption-col", default="caption")
    parser.add_argument("--context-col", default="mention_contexts_json")
    
    args = parser.parse_args()
    
    process_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        adapter_dir=args.adapter_dir,
        caption_col=args.caption_col,
        context_col=args.context_col,
    )


if __name__ == "__main__":
    main()
