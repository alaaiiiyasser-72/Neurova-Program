from pathlib import Path
import torch


# Project Paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "models" / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train_processed.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test_processed.csv"

VOCAB_PATH = PROCESSED_DATA_DIR / "vocabulary.json"

X_TRAIN_PATH = PROCESSED_DATA_DIR / "X_train.pt"
X_VAL_PATH = PROCESSED_DATA_DIR / "X_val.pt"
X_TEST_PATH = PROCESSED_DATA_DIR / "X_test.pt"

Y_TRAIN_PATH = PROCESSED_DATA_DIR / "y_train.pt"
Y_VAL_PATH = PROCESSED_DATA_DIR / "y_val.pt"
Y_TEST_PATH = PROCESSED_DATA_DIR / "y_test.pt"

TEST_IDS_PATH = PROCESSED_DATA_DIR / "test_ids.csv"


# Labels

LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

NUM_CLASSES = len(LABEL_COLUMNS)


# Preprocessing Configuration

MAX_LEN = 256
MAX_WORDS = 30000
MIN_FREQ = 1

PAD_IDX = 0
UNK_IDX = 1


# Model Configuration

EMBED_DIM = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3


# Training Configuration

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10

WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 3

THRESHOLD = 0.5


# Device

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Reproducibility

RANDOM_SEED = 42
