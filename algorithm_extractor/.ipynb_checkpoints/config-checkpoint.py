"""
Configuration for Algorithm Extractor.
"""

from pathlib import Path
import re

# =============================================================================
# Paths
# =============================================================================

PROJECT_ROOT = Path(".").resolve()
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Default paths
DEFAULT_TRAIN_FILE = PROJECT_ROOT / "train.jsonl"
DEFAULT_VALID_FILE = PROJECT_ROOT / "valid.jsonl"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "lora_adapter"

# =============================================================================
# Model Configuration
# =============================================================================

BASE_MODEL = "google/flan-t5-base"

# LoRA configuration
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q", "v"]

# =============================================================================
# Training Configuration
# =============================================================================

BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
MAX_INPUT_LENGTH = 1024
MAX_OUTPUT_LENGTH = 64

# =============================================================================
# Dataset Configuration
# =============================================================================

DATASET_NAME = "mawadalla/scientific-figures-captions-context"
VALID_FRACTION = 0.05
MAX_SAMPLES = 200000
MIN_EVIDENCE_CHARS = 120

# =============================================================================
# Regex Patterns
# =============================================================================

# Filter to quantum-related text
QUANTUM_FILTER = re.compile(
    r"\b(quantum|qubit|qft|iqft|qpe|vqe|qaoa|toffoli|cnot|cz|surface code|stabilizer|ansatz|hamiltonian)\b",
    re.IGNORECASE,
)

# High-precision name patterns
PATTERNS = [
    # X algorithm / X's algorithm
    re.compile(r"\b([A-Z][A-Za-z0-9\-+()/'' ]{1,60}?)\s+(algorithm)\b"),
    # X protocol
    re.compile(r"\b([A-Z][A-Za-z0-9\-+()/'' ]{1,60}?)\s+(protocol)\b"),
    # X ansatz
    re.compile(r"\b([A-Z][A-Za-z0-9\-+()/'' ]{1,60}?)\s+(ansatz)\b"),
    # X code (surface code, repetition code, etc.)
    re.compile(r"\b([A-Z][A-Za-z0-9\-+()/'' ]{1,60}?)\s+(code)\b"),
    # Named transforms/estimation
    re.compile(r"\b(quantum\s+fourier\s+transform|inverse\s+quantum\s+fourier\s+transform|phase\s+estimation)\b", re.IGNORECASE),
    # Common acronyms
    re.compile(r"\b(QFT|iQFT|QPE|VQE|QAOA|HHL|QSVT|LCU)\b"),
    # Surface code explicitly
    re.compile(r"\b(surface\s+code|rotated\s+surface\s+code)\b", re.IGNORECASE),
]

# Bad prefix pattern for filtering
BAD_PREFIX = re.compile(r"^(this|our|an|a|the|these|such)\b", re.IGNORECASE)

# =============================================================================
# Prompt Template
# =============================================================================

PROMPT_TEMPLATE = (
    "Extract the quantum algorithm / problem / protocol / ansatz / error-correcting code name "
    "explicitly stated in the text.\n"
    "If none is explicitly stated, output: unknown\n\n"
    "TEXT:\n{evidence}\n\nNAME:"
)
