# Quantum Circuit Extraction from Research Papers

A NLP pipeline for extracting quantum circuit figures, gate information, and algorithm names from arXiv research papers. This project combines PDF processing, computer vision, OCR, and machine learning to automatically identify and extract quantum circuit diagrams along with their associated metadata.

## Overview

This project implements a multi-stage pipeline that:
1. **Extracts circuit figures** from PDF papers using sentence classification and figure detection
2. **Detects quantum gates** in extracted images using OCR (PaddleOCR)
3. **Identifies algorithm names** using a fine-tuned language model (LoRA-adapted Flan-T5)
4. **Generates structured metadata** for all extracted circuits

The pipeline processes arXiv papers and produces a dataset of quantum circuit images with associated gates, captions, mentions, and algorithm names.

## Features

- **Automated PDF Processing**: Downloads and processes arXiv papers automatically
- **Intelligent Figure Detection**: Uses sentence transformers to identify circuit-related figure mentions in text
- **Circuit Verification**: Validates extracted images using geometric checks (wire detection) and OCR-based gate detection
- **Gate Extraction**: OCR-based detection of quantum gates (CNOT, Hadamard, rotation gates, etc.)
- **Algorithm Extraction**: Fine-tuned Flan-T5 model extracts quantum algorithm/protocol names from captions and context
- **Structured Output**: Generates CSV files and JSON metadata for downstream analysis
- **Gallery Viewer**: Interactive visualization of extracted circuit images

## Project Structure

```
Quantum_Circuit_extraction/
├── algorithm_extractor/          # Algorithm name extraction using LoRA-finetuned Flan-T5
│   ├── config.py                 # Configuration settings
│   ├── dataset.py                # Dataset building from scientific papers
│   ├── inference.py              # Algorithm extraction inference
│   └── train.py                  # LoRA adapter training
│
├── circuit_figure_extractor/     # Main circuit figure extraction module
│   ├── main.py                   # Batch processing entry point
│   ├── classifier.py             # Sentence classifier for circuit mentions
│   ├── figure_extraction.py      # PDF figure extraction and cropping
│   ├── circuit_verifier.py       # Circuit image validation
│   ├── mention_scoring.py        # Scoring figures by text mentions
│   ├── pdf_utils.py              # PDF download and processing utilities
│   └── config.py                 # Configuration settings
│
├── gate_extractor/               # OCR-based gate detection
│   └── ocr_extractor.py          # PaddleOCR-based gate extraction
│
├── sentence_classifier/          # Sentence-level circuit mention classifier
│   ├── model.py                  # Classifier model architecture
│   ├── train.py                  # Training script
│   ├── scorer.py                 # Inference and scoring
│   └── config.py                 # Model configuration
│
├── paragraph_generator/          # Synthetic dataset generation
│   ├── generator.py              # Paragraph generation for training
│   └── templates.py              # Text templates
│
├── gallery_viewer/               # Visualization tools
│   └── viewer.py                 # Interactive gallery display
│
├── Run_Full_Pipeline.ipynb       # Main pipeline notebook
├── build_image_metadata.py       # Metadata JSON builder
├── paper_list_30.txt             # List of arXiv paper IDs
└── requirements.txt              # Python dependencies
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster processing)
- At least 8GB RAM (16GB+ recommended)

### Setup

1. **Clone the repository** (or navigate to the project directory)

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download spaCy language model** (for better sentence splitting):
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Prepare paper list**: Create a text file with arXiv IDs (one per line), or use the provided `paper_list_30.txt`

## Usage

### Quick Start

The easiest way to run the full pipeline is through the Jupyter notebook:

```bash
jupyter notebook Run_Full_Pipeline.ipynb
```

The notebook will:
1. Train models if they don't exist (sentence classifier and LoRA adapter)
2. Extract circuit figures from papers
3. Detect gates in extracted images
4. Extract algorithm names
5. Generate final CSV and JSON metadata

### Command Line Usage

#### Extract Circuit Figures Only

```bash
python -m circuit_figure_extractor.main \
    --paperlist paper_list_30.txt \
    --target-figures 250 \
    --model models/circuit_text_classifier.pt
```

#### Extract Algorithm Names from CSV

```bash
python -m algorithm_extractor.inference \
    --input-csv outputs/stage2_mentions_first.csv \
    --output-csv final_results.csv \
    --adapter-dir lora_adapter
```

### Programmatic Usage

```python
from gate_extractor import GateExtractor
from circuit_figure_extractor import run_batch
from algorithm_extractor import AlgorithmExtractor

# Initialize gate extractor
gate_extractor = GateExtractor()

# Extract circuit figures
run_batch(
    paperlist="paper_list_30.txt",
    target_figures=250,
    text_model_path="models/circuit_text_classifier.pt",
    gate_extractor=gate_extractor,
)

# Extract algorithm names
algo_extractor = AlgorithmExtractor("lora_adapter")
algorithm_name = algo_extractor.extract("Caption: QAOA circuit for MaxCut...")
```

## Pipeline Stages

### Stage 1: Circuit Figure Extraction

- **Input**: List of arXiv paper IDs
- **Process**:
  1. Downloads PDFs from arXiv
  2. Uses sentence classifier to identify circuit-related figure mentions
  3. Extracts and crops figure regions from PDFs
  4. Verifies images using geometric checks (wire detection) and OCR
  5. Extracts gate labels using PaddleOCR
- **Output**: CSV file with circuit images and gate information

### Stage 2: Algorithm Name Extraction

- **Input**: CSV from Stage 1 (with captions and mention contexts)
- **Process**:
  1. Uses LoRA-finetuned Flan-T5 model
  2. Extracts algorithm/protocol names from captions and context
  3. Handles cases where no algorithm is explicitly mentioned
- **Output**: Updated CSV with `algorithm_name` column

### Stage 3: Metadata Generation

- **Input**: Final CSV with all extracted information
- **Process**: Builds structured JSON metadata for all images
- **Output**: `outputs/images_metadata.json`

## Model Training

### Sentence Classifier

The sentence classifier identifies circuit-related mentions in paper text:

```python
from sentence_classifier import train_classifier

train_classifier(
    dataset_path="data/sentence_classifier_dataset.csv",
    output_dir="models/",
    epochs=11
)
```

### LoRA Adapter for Algorithm Extraction

The LoRA adapter is fine-tuned on quantum-related scientific figure captions:

```python
from algorithm_extractor import build_dataset, train_lora

# Build dataset from scientific papers
build_dataset(
    output_train="train.jsonl",
    output_valid="valid.jsonl",
    max_samples=50000
)

# Train LoRA adapter
train_lora(
    train_file="train.jsonl",
    valid_file="valid.jsonl",
    output_dir="lora_adapter",
    epochs=2
)
```

## Output Format

### CSV Output

The final CSV (`final_results_30.csv`) contains:

- `arxiv_id`: arXiv paper identifier
- `fig_no`: Figure number in the paper
- `page`: Page number (1-indexed)
- `caption`: Full figure caption text
- `image_path`: Path to extracted image file
- `mention_score`: Number of circuit-related mentions
- `mention_contexts_json`: JSON array of mention contexts
- `text_positions_json`: JSON array of text positions (page, char_start, char_end)
- `gates`: JSON array of detected gate labels
- `gate_count`: Total number of gates detected
- `algorithm_name`: Extracted algorithm/protocol name

### JSON Metadata

The metadata JSON (`outputs/images_metadata.json`) has the structure:

```json
{
  "2407.06684_p4_fig6.png": {
    "arxiv_id": "2407.06684",
    "page": 4,
    "figure_number": 6,
    "quantum_gates": ["h", "cx", "rz"],
    "quantum_problem": "QAOA",
    "descriptions": ["caption text...", "mention context 1..."],
    "text_positions": [
      [[4, 1234], [4, 1456]],
      [[5, 567], [5, 789]]
    ]
  }
}
```

## Configuration

Key configuration files:
- `circuit_figure_extractor/config.py`: Figure extraction settings
- `sentence_classifier/config.py`: Classifier model settings
- `algorithm_extractor/config.py`: Algorithm extraction settings

## Dependencies

Major dependencies:
- **PyMuPDF**: PDF processing
- **PaddleOCR**: OCR for gate detection
- **PyTorch**: Deep learning framework
- **Transformers**: Pre-trained language models
- **sentence-transformers**: Sentence embeddings
- **PEFT**: Parameter-efficient fine-tuning (LoRA)
- **OpenCV**: Image processing
- **spaCy**: NLP utilities

See `requirements.txt` for complete list with versions.

## Gallery Viewer

View extracted circuit images interactively:

```python
from gallery_viewer import display_gallery

display_gallery(
    figures_dir="outputs/images_30",
    csv_path="outputs/stage2_mentions_first.csv",
    image_width=220
)
```

**Note**: This project was developed as part of an NLP course project focused on extracting structured information from scientific papers in the quantum computing domain.

