"""
config.py
=========
Central configuration for the Kannada Sign Language
LSTM + Transformer Hybrid System.

All constants are defined here so every other file just imports from config.
"""

import os

# ─────────────────────────────────────────────────────────────────────────────
# Kannada alphabet labels
# ─────────────────────────────────────────────────────────────────────────────

# 10 Vowels
VOWEL_LABELS = [
    "ಅ", "ಅಂ", "ಇ", "ಈ", "ಉ",
    "ಊ", "ಎ", "ಏ", "ಐ", "ಔ",
]

# 34 Consonants
CONSONANT_LABELS = [
    "ಕ", "ಖ", "ಗ", "ಘ", "ಙ",
    "ಚ", "ಛ", "ಜ", "ಝ", "ಞ",
    "ಟ", "ಠ", "ಡ", "ಢ", "ಣ",
    "ತ", "ಥ", "ದ", "ಧ", "ನ",
    "ಪ", "ಫ", "ಬ", "ಭ", "ಮ",
    "ಯ", "ರ", "ಲ", "ಳ", "ವ",
    "ಶ", "ಷ", "ಸ", "ಹ",
]

# All 44 labels combined (vowels first, then consonants)
ALL_LABELS = VOWEL_LABELS + CONSONANT_LABELS

NUM_VOWEL_CLASSES     = len(VOWEL_LABELS)      # 10
NUM_CONSONANT_CLASSES = len(CONSONANT_LABELS)  # 34
NUM_ALL_CLASSES       = len(ALL_LABELS)        # 44

# ─────────────────────────────────────────────────────────────────────────────
# Dataset paths
# ─────────────────────────────────────────────────────────────────────────────
VOWEL_DATASET_DIR     = "dataset/dataset_vowels"
CONSONANT_DATASET_DIR = "dataset/dataset_consonants"

# ─────────────────────────────────────────────────────────────────────────────
# Feature vector dimensions (same as original system)
# ─────────────────────────────────────────────────────────────────────────────
NUM_LANDMARKS         = 21
COORDS_PER_POINT      = 3
SINGLE_HAND_FEATURES  = NUM_LANDMARKS * COORDS_PER_POINT   # 63
BOTH_HANDS_FEATURES   = SINGLE_HAND_FEATURES * 2           # 126
NUM_FACE_KEYPOINTS    = 20
FACE_FEATURES         = NUM_FACE_KEYPOINTS * COORDS_PER_POINT  # 60
FEATURE_SIZE          = BOTH_HANDS_FEATURES + FACE_FEATURES    # 186

# Key face landmark indices (same as original — do not change)
FACE_KEY_INDICES = [
    70, 63,       # Left eyebrow
    300, 293,     # Right eyebrow
    33, 133,      # Left eye corners
    362, 263,     # Right eye corners
    1, 4,         # Nose tip & bridge
    61, 291,      # Mouth corners
    13, 14, 17,   # Lips
    234, 454,     # Cheeks
    152,          # Chin
    10, 9,        # Forehead
]

# ─────────────────────────────────────────────────────────────────────────────
# Sequence / temporal settings
# ─────────────────────────────────────────────────────────────────────────────
# How many consecutive frames to treat as one gesture sequence.
# 30 frames ≈ 1 second at 30fps — enough to capture a full sign gesture.
SEQUENCE_LENGTH = 30

# How many frames to slide the window forward between sequences
# (smaller = more training data via overlap; 1 = maximum overlap)
WINDOW_STRIDE = 5

# ─────────────────────────────────────────────────────────────────────────────
# Model architecture hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
LSTM_UNITS          = 128    # Units in each LSTM layer
LSTM_DROPOUT        = 0.30   # Dropout inside LSTM
TRANSFORMER_DIM     = 128    # Projection dim into Transformer
NUM_HEADS           = 4      # Multi-head attention heads (must divide TRANSFORMER_DIM)
TRANSFORMER_FF_DIM  = 256    # Feed-forward dim inside Transformer block
TRANSFORMER_DROPOUT = 0.20   # Dropout inside Transformer
DENSE_UNITS_1       = 256    # First dense layer after Transformer
DENSE_UNITS_2       = 128    # Second dense layer
CLASSIFIER_DROPOUT  = 0.40   # Dropout before final classifier

# ─────────────────────────────────────────────────────────────────────────────
# Training hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
TEST_SIZE      = 0.15
VAL_SIZE       = 0.15
RANDOM_SEED    = 42
BATCH_SIZE     = 32
EPOCHS         = 100
LEARNING_RATE  = 0.0005
LABEL_SMOOTHING = 0.10       # Prevents overconfidence

# ─────────────────────────────────────────────────────────────────────────────
# Model & output paths
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR = "models"

# LSTM + Transformer hybrid (separate vowel/consonant models)
VOWEL_MODEL_PATH       = os.path.join(MODEL_DIR, "vowel_lstm_transformer")
CONSONANT_MODEL_PATH   = os.path.join(MODEL_DIR, "consonant_lstm_transformer")
VOWEL_LABELS_PATH      = os.path.join(MODEL_DIR, "vowel_labels.json")
CONSONANT_LABELS_PATH  = os.path.join(MODEL_DIR, "consonant_labels.json")

# Training plots
VOWEL_HISTORY_PLOT       = os.path.join(MODEL_DIR, "vowel_history.png")
CONSONANT_HISTORY_PLOT   = os.path.join(MODEL_DIR, "consonant_history.png")
VOWEL_CONFUSION_PLOT     = os.path.join(MODEL_DIR, "vowel_confusion.png")
CONSONANT_CONFUSION_PLOT = os.path.join(MODEL_DIR, "consonant_confusion.png")

# ─────────────────────────────────────────────────────────────────────────────
# Real-time prediction settings
# ─────────────────────────────────────────────────────────────────────────────
CAMERA_INDEX          = 0
CONFIDENCE_THRESHOLD  = 0.70   # Minimum confidence to display/accept a prediction
STABLE_FRAMES         = 20     # Frames gesture must stay stable to append
APPEND_COOLDOWN_SEC   = 1.5    # Minimum seconds between appending letters

# Kannada font for rendering Unicode text with OpenCV
FONT_PATH = os.path.join("assets", "NotoSansKannada-Regular.ttf")

# ─────────────────────────────────────────────────────────────────────────────
# Index → label mappings
# ─────────────────────────────────────────────────────────────────────────────
VOWEL_INDEX_TO_LABEL     = {i: l for i, l in enumerate(VOWEL_LABELS)}
CONSONANT_INDEX_TO_LABEL = {i: l for i, l in enumerate(CONSONANT_LABELS)}
