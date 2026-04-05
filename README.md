# Kannada Sign Language Recognition
## LSTM + Transformer Hybrid System

A deep learning system for recognizing all **44 Kannada alphabets** (10 vowels + 34 consonants) from hand gesture images and videos using a **Bidirectional LSTM + Transformer Encoder** hybrid architecture.

---

## Project Structure

```
kannada_lstm_transformer/
│
├── config.py                        ← All constants and hyperparameters
│
├── models/
│   └── lstm_transformer_model.py   ← Core model architecture
│
├── preprocessing/
│   └── preprocess.py               ← Feature extraction & sequence building
│
├── training/
│   └── train.py                    ← Full training pipeline
│
├── prediction/
│   └── predict.py                  ← Real-time webcam prediction
│
├── utils/
│   ├── shared_utils.py             ← Shared helpers (logging, normalization, HUD)
│   └── metrics.py                  ← All evaluation metrics and plots
│
├── assets/
│   └── NotoSansKannada-Regular.ttf ← Required Kannada font (download separately)
│
├── app.py                           ← Optional Streamlit web UI
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Download the Kannada font (required for rendering text on screen)
# Download NotoSansKannada-Regular.ttf from Google Fonts:
# https://fonts.google.com/noto/specimen/Noto+Sans+Kannada
# Place it in: assets/NotoSansKannada-Regular.ttf
```

---

## Setup: Dataset

Your existing dataset structure works **without any changes**:

```
dataset_vowels/
    ಅ/          ← folder named with the Kannada letter
        img1.jpg
        img2.jpg
    ಅಂ/
        ...
    (10 folders total)

dataset_consonants/
    ಕ/
        img1.jpg
    ಖ/
        ...
    (34 folders total)
```

> If you have HEIC images from iPhone, run first:
> ```bash
> python convert_heic.py
> ```

---

## Training

```bash
# Train both models (recommended)
python training/train.py --model both

# Train only vowel model (10 classes)
python training/train.py --model vowels

# Train only consonant model (34 classes)
python training/train.py --model consonants

# Train with more augmentation (more data copies)
python training/train.py --model both --aug-copies 3
```

Training output:
- `models/vowel_lstm_transformer.keras`   — saved vowel model
- `models/consonant_lstm_transformer.keras` — saved consonant model
- `models/vowel_labels.json`
- `models/consonant_labels.json`
- `models/vowel_history.png`              — accuracy/loss curves
- `models/consonant_history.png`
- `models/vowel_confusion.png`            — confusion matrix
- `models/consonant_confusion.png`
- `models/vowel_per_class.png`            — per-class precision/recall/F1

---

## Real-Time Prediction (Webcam)

```bash
python prediction/predict.py
```

Controls:
| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |
| `C` | Clear text buffer |
| `SPACE` | Add space |
| `V` | Force vowel model only |
| `N` | Force consonant model only |
| `A` | Auto mode (ensemble, default) |
| `S` | Save current frame as image |

---

## Web UI (Optional)

```bash
pip install streamlit
streamlit run app.py
```

Opens in your browser. Features:
- Upload image → get prediction + top-5 alternatives
- View training plots
- Model architecture explanation
- Full alphabet reference

---

## Architecture Deep-Dive

### Why LSTM + Transformer beats a plain MLP

The original system uses an MLP that sees **one frame at a time** (186 numbers).
The new system processes a **sequence of 30 frames**, understanding the gesture as motion over time.

```
INPUT (batch=32, sequence=30 frames, features=186)
│
├── HAND BRANCH (frames × 126 hand features)
│   ├── TimeDistributed Dense(128)    # per-frame projection
│   ├── Bidirectional LSTM(128)       # learns motion in both directions
│   └── Bidirectional LSTM(64)        # deeper temporal abstraction
│
├── FACE BRANCH (frames × 60 face features) [Vowels only]
│   ├── TimeDistributed Dense(64)
│   └── LSTM(64)
│
├── Concatenate branches → (batch, 30, 192)
├── TimeDistributed Dense(128)        # project to Transformer dim
├── Positional Encoding (learnable)   # inject frame order information
│
├── Transformer Encoder Block 1
│   ├── Multi-Head Attention (4 heads) → each frame attends to all others
│   ├── Add + LayerNorm               # residual connection
│   ├── Feed-Forward Network (GELU)   # non-linear transformation
│   └── Add + LayerNorm
│
├── Transformer Encoder Block 2      (same structure, deeper reasoning)
│
├── GlobalAveragePooling1D           # collapse time → one vector per sequence
│
├── Dense(256) + BatchNorm + Dropout(0.4)
├── Dense(128) + BatchNorm + Dropout(0.3)
└── Dense(10 or 34) + Softmax        # vowels=10, consonants=34
```

### Key Innovations

**Bidirectional LSTM** reads each gesture sequence forward AND backward,
so the model understands "how the hand moved" — not just where it ended up.

**Transformer Encoder** with Multi-Head Attention allows any frame to
directly attend to any other frame. Frame 1 can look at frame 29 to
understand the full arc of the gesture, solving the long-range dependency
problem that plain LSTMs struggle with.

**Learnable Positional Encoding** teaches the model that "frame 15 of this
gesture" is different from "frame 1" — it learns the importance of each
temporal position from the data.

**Dual-branch design** (Hand + Face) keeps the separation from the original
system, but now applies it across the temporal dimension.

---

## Hyperparameter Guide

All hyperparameters are in `config.py`. Key ones:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `SEQUENCE_LENGTH` | 30 | Frames per gesture. Higher = more context. |
| `LSTM_UNITS` | 128 | LSTM capacity. Higher = more expressive. |
| `TRANSFORMER_DIM` | 128 | Attention dimension. Must = num_heads × head_dim. |
| `NUM_HEADS` | 4 | Attention heads. 4 or 8 recommended. |
| `TRANSFORMER_FF_DIM` | 256 | FFN inner dimension (usually 2× TRANSFORMER_DIM). |
| `LEARNING_RATE` | 0.0005 | Lower for fine-tuning, higher for initial training. |
| `BATCH_SIZE` | 32 | Higher = faster but may need more GPU memory. |
| `LABEL_SMOOTHING` | 0.10 | Reduces overconfidence. Try 0.05–0.15. |

---

## Accuracy Improvement Tips

1. **More data per class**: 100–200 images per letter is a good target.
2. **Video dataset**: Record short videos (2–3 sec) of each gesture for true temporal sequences.
3. **Increase SEQUENCE_LENGTH to 45**: Better for complex motions.
4. **Stack 3 Transformer blocks**: Deeper = more expressive (set `num_transformer_blocks=3`).
5. **Increase LSTM_UNITS to 256**: More capacity for complex gesture patterns.
6. **Try transfer learning**: Pre-train on all 44 classes together, then fine-tune per model.
7. **Ensemble calibration**: Use temperature scaling on logits instead of raw softmax.
8. **More augmentation**: Increase `aug_copies` to 3 or 4 in `train.py`.

---

## Troubleshooting

**"No sequences extracted"**: MediaPipe can't detect hands. Check:
- Images are well-lit with clear hand visibility
- Run `convert_heic.py` if using iPhone images

**Low accuracy on consonants**: 34 classes is challenging. Try:
- More images per class (aim for 150+)
- Increase `LSTM_UNITS` to 256 in `config.py`
- Set `aug_copies=4` when training

**Webcam prediction is slow**: The model runs inference on every frame.
- Reduce `SEQUENCE_LENGTH` to 20 in `config.py`
- Use a dedicated GPU if available
