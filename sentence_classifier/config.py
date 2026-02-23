"""
Configuration for Sentence Classifier.
"""

from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

PROJECT_ROOT = Path(".").resolve()
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# Default paths
DEFAULT_DATASET = DATA_DIR / "sentence_classifier_dataset.csv"
DEFAULT_CHECKPOINT = MODEL_DIR / "circuit_text_classifier.pt"

# =============================================================================
# Model Configuration
# =============================================================================

# Sentence transformer encoder
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Classifier architecture
HIDDEN_DIM = 256
DROPOUT = 0.2

# =============================================================================
# Training Configuration
# =============================================================================

# Training hyperparameters
LEARNING_RATE = 2e-4
BATCH_SIZE = 32
NUM_EPOCHS = 11
TEST_SIZE = 0.2
RANDOM_SEED = 42

# Classification threshold (high for precision)
DEFAULT_THRESHOLD = 0.9
