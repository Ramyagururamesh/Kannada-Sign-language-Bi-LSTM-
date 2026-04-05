"""
app.py
=======
Optional Web UI for Kannada Sign Language Recognition
Built with Streamlit — runs in your browser.

Features:
  • Upload an image → get Kannada letter prediction
  • View model architecture summary
  • View training plots (history, confusion matrix)
  • Attention visualization (which frames the model focused on)

Usage:
    pip install streamlit
    streamlit run app.py
"""

import os
import sys
import numpy as np
import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import streamlit as st
    st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Kannada:wght@400;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Noto Sans Kannada', sans-serif;
}

.big-font {
    font-size: 80px !important;
    font-weight: 700;
    text-align: center;
}

.result-box {
    font-size: 60px !important;
    font-weight: bold;
    color: #4A6CF7;
}

</style>
""", unsafe_allow_html=True)
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    print("Install Streamlit: pip install streamlit")
    print("Then run: streamlit run app.py")
    sys.exit(1)

import tensorflow as tf
from PIL import Image
import io

from config import (
    VOWEL_MODEL_PATH, CONSONANT_MODEL_PATH,
    VOWEL_LABELS_PATH, CONSONANT_LABELS_PATH,
    VOWEL_LABELS, CONSONANT_LABELS, ALL_LABELS,
    VOWEL_HISTORY_PLOT, CONSONANT_HISTORY_PLOT,
    VOWEL_CONFUSION_PLOT, CONSONANT_CONFUSION_PLOT,
    CONFIDENCE_THRESHOLD, SEQUENCE_LENGTH,
    MODEL_DIR,
)
from models.lstm_transformer_model import CUSTOM_OBJECTS
from utils.shared_utils import load_label_map, normalize_hand_landmarks, normalize_face_landmarks
from preprocessing.preprocess import extract_frame_features, build_sequence_from_image

import mediapipe as mp


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Kannada Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 2px solid #667eea;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .kannada-char {
        font-size: 5rem;
        color: #00ff88;
        font-weight: bold;
    }
    .confidence-text {
        font-size: 1.4rem;
        color: #aaa;
    }
    .model-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: bold;
    }
    .vowel-badge   { background: #004d7a; color: #00cfff; }
    .consonant-badge { background: #4d3700; color: #ffc800; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models_cached():
    """Load models once and cache for the session."""
    models_ready = True
    vowel_model = consonant_model = None
    vowel_labels = consonant_labels = {}

    if os.path.exists(VOWEL_MODEL_PATH):
        try:
            vowel_model = tf.keras.models.load_model(
                VOWEL_MODEL_PATH, custom_objects=CUSTOM_OBJECTS
            )
            vowel_labels = load_label_map(VOWEL_LABELS_PATH)
        except Exception as e:
            st.error(f"Failed to load vowel model: {e}")
            models_ready = False
    else:
        models_ready = False

    if os.path.exists(CONSONANT_MODEL_PATH):
        try:
            consonant_model = tf.keras.models.load_model(
                CONSONANT_MODEL_PATH, custom_objects=CUSTOM_OBJECTS
            )
            consonant_labels = load_label_map(CONSONANT_LABELS_PATH)
        except Exception as e:
            st.error(f"Failed to load consonant model: {e}")
            models_ready = False
    else:
        models_ready = False

    return vowel_model, consonant_model, vowel_labels, consonant_labels, models_ready


# ─────────────────────────────────────────────────────────────────────────────
# Prediction helper
# ─────────────────────────────────────────────────────────────────────────────

def predict_image(image_bgr, vowel_model, consonant_model,
                  vowel_labels, consonant_labels):
    """
    Predict Kannada letter from an uploaded image.
    Returns prediction details or None if no hand detected.
    """
    # Build sequence from static image
    v_seq = build_sequence_from_image(image_bgr, use_face=True)
    c_seq = build_sequence_from_image(image_bgr, use_face=False)

    if v_seq is None and c_seq is None:
        return None

    results = {}

    if vowel_model is not None and v_seq is not None:
        v_batch = v_seq[np.newaxis, ...]  # (1, SEQ_LEN, 186)
        v_proba = vowel_model.predict(v_batch, verbose=0)[0]
        v_idx   = int(np.argmax(v_proba))
        results["vowel"] = {
            "label":      vowel_labels.get(v_idx, "?"),
            "confidence": float(v_proba[v_idx]),
            "proba":      v_proba,
            "top5_idx":   np.argsort(v_proba)[::-1][:5],
        }

    if consonant_model is not None and c_seq is not None:
        c_batch = c_seq[np.newaxis, ...]
        c_proba = consonant_model.predict(c_batch, verbose=0)[0]
        c_idx   = int(np.argmax(c_proba))
        results["consonant"] = {
            "label":      consonant_labels.get(c_idx, "?"),
            "confidence": float(c_proba[c_idx]),
            "proba":      c_proba,
            "top5_idx":   np.argsort(c_proba)[::-1][:5],
        }

    # Determine winner
    v_conf = results.get("vowel", {}).get("confidence", 0)
    c_conf = results.get("consonant", {}).get("confidence", 0)
    winner = "vowel" if v_conf >= c_conf else "consonant"

    return {
        "winner":   winner,
        "results":  results,
        "v_conf":   v_conf,
        "c_conf":   c_conf,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown('<div class="main-header">🤟 Kannada Sign Language Recognition</div>',
                unsafe_allow_html=True)
    st.markdown("*LSTM + Transformer Hybrid Model — All 44 Kannada Alphabets*")
    st.divider()

    # Sidebar
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/0/08/Kannada_language_logo.svg/200px-Kannada_language_logo.svg.png",
                 width=100)
        st.markdown("### Navigation")
        page = st.radio("Go to:", [
            "🔮 Predict",
            "📊 Training Plots",
            "📖 Model Info",
            "🔤 All Labels",
        ])

        st.divider()
        st.markdown("### Model Status")

    # Load models
    (vowel_model, consonant_model,
     vowel_labels, consonant_labels, models_ready) = load_models_cached()

    if models_ready:
        with st.sidebar:
            st.success("✅ Vowel Model Ready")
            st.success("✅ Consonant Model Ready")
    else:
        with st.sidebar:
            st.error("❌ Models not found")
            st.info("Run: `python training/train.py --model both`")

    # ── Page: Predict ──────────────────────────────────────────────────────────
    if page == "🔮 Predict":
        st.subheader("Upload a Sign Language Image")
        st.info("Upload an image of a Kannada sign language gesture. The model will predict which letter it is.")

        col1, col2 = st.columns([1, 1])

        with col1:
            uploaded = st.file_uploader(
                "Choose an image...",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
            )

            if uploaded:
                # Decode image
                file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
                image_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                image_rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                st.image(image_rgb, caption="Uploaded Image", use_column_width=True)

        with col2:
            if uploaded and models_ready:
                with st.spinner("Running LSTM+Transformer inference..."):
                    pred = predict_image(
                        image_bgr, vowel_model, consonant_model,
                        vowel_labels, consonant_labels,
                    )

                if pred is None:
                    st.error("❌ No hand detected in this image. Please try another.")
                else:
                    winner = pred["winner"]
                    win_res = pred["results"][winner]
                    label = win_res["label"]
                    conf  = win_res["confidence"]
                    badge_class = "vowel-badge" if winner == "vowel" else "consonant-badge"
                    badge_text  = "VOWEL MODEL" if winner == "vowel" else "CONSONANT MODEL"

                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="kannada-char">{label}</div>
                        <div class="confidence-text">Confidence: {conf*100:.1f}%</div>
                        <br>
                        <span class="model-badge {badge_class}">{badge_text}</span>
                    </div>
                    """, unsafe_allow_html=True)

                    # Show both model scores
                    st.markdown("**Both model scores:**")
                    c1, c2 = st.columns(2)
                    with c1:
                        v = pred["results"].get("vowel", {})
                        if v:
                            st.metric(
                                f"Vowel: {v['label']}",
                                f"{v['confidence']*100:.1f}%",
                            )
                    with c2:
                        c = pred["results"].get("consonant", {})
                        if c:
                            st.metric(
                                f"Consonant: {c['label']}",
                                f"{c['confidence']*100:.1f}%",
                            )

                    # Top-5 predictions
                    st.markdown("**Top-5 predictions:**")
                    for rank, idx in enumerate(win_res["top5_idx"]):
                        labels_list = (VOWEL_LABELS if winner == "vowel"
                                       else CONSONANT_LABELS)
                        lbl = labels_list[idx] if idx < len(labels_list) else "?"
                        pct = float(win_res["proba"][idx]) * 100
                        st.progress(pct / 100, text=f"#{rank+1} {lbl}  —  {pct:.1f}%")

            elif not models_ready:
                st.warning("Train the models first, then refresh this page.")

    # ── Page: Training Plots ───────────────────────────────────────────────────
    elif page == "📊 Training Plots":
        st.subheader("Training History & Evaluation Plots")

        tabs = st.tabs(["Vowel Model", "Consonant Model"])

        def show_plots(history_path, confusion_path, tag):
            c1, c2 = st.columns(2)
            with c1:
                if os.path.exists(history_path):
                    st.image(history_path, caption=f"{tag} — Training History",
                             use_column_width=True)
                else:
                    st.info(f"No history plot found. Train the {tag} model first.")
            with c2:
                if os.path.exists(confusion_path):
                    st.image(confusion_path, caption=f"{tag} — Confusion Matrix",
                             use_column_width=True)
                else:
                    st.info(f"No confusion matrix found.")

        with tabs[0]:
            show_plots(VOWEL_HISTORY_PLOT, VOWEL_CONFUSION_PLOT, "Vowel")
        with tabs[1]:
            show_plots(CONSONANT_HISTORY_PLOT, CONSONANT_CONFUSION_PLOT, "Consonant")

    # ── Page: Model Info ───────────────────────────────────────────────────────
    elif page == "📖 Model Info":
        st.subheader("LSTM + Transformer Hybrid Architecture")
        st.markdown("""
        ### Why this model is better than a plain MLP

        | Feature | Original MLP | New LSTM+Transformer |
        |---------|-------------|---------------------|
        | Input | Single frame (186d) | Sequence of 30 frames |
        | Temporal understanding | ❌ None | ✅ BiLSTM + Transformer |
        | Global frame attention | ❌ None | ✅ Multi-Head Attention |
        | Position awareness | ❌ None | ✅ Positional Encoding |
        | Gesture context | ❌ None | ✅ Full sequence context |

        ### Architecture

        ```
        INPUT (batch, 30, 186)
        ├── Hand Branch (0:126)
        │   ├── TimeDistributed Dense → 128
        │   ├── Bidirectional LSTM (128) → (batch, 30, 256)
        │   └── Bidirectional LSTM (64)  → (batch, 30, 128)
        ├── Face Branch (126:186)  [Vowels only]
        │   ├── TimeDistributed Dense → 64
        │   └── LSTM (64) → (batch, 30, 64)
        ├── Concatenate → (batch, 30, 192)
        ├── Project → (batch, 30, 128)
        ├── Positional Encoding (learnable)
        ├── Transformer Block 1
        │   ├── Multi-Head Attention (4 heads)
        │   ├── Add + LayerNorm
        │   ├── FFN (GELU): 128 → 256 → 128
        │   └── Add + LayerNorm
        ├── Transformer Block 2  (same structure)
        ├── GlobalAveragePooling1D → (batch, 128)
        ├── Dense 256 + BN + Dropout(0.4)
        ├── Dense 128 + BN + Dropout(0.3)
        └── Dense 10/34, Softmax
        ```

        ### Key Techniques
        - **Bidirectional LSTM**: Processes gesture sequence in both directions
        - **Transformer Encoder**: Captures global relationships between any two frames
        - **Learnable Positional Encoding**: Model learns importance of each temporal position
        - **Label Smoothing**: Prevents overconfidence, improves calibration
        - **Data Augmentation**: Noise + scaling + time jitter for better generalization
        """)

    # ── Page: All Labels ──────────────────────────────────────────────────────
    elif page == "🔤 All Labels":
        st.subheader("All 44 Kannada Alphabets")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Vowels (10)")
            for i, label in enumerate(VOWEL_LABELS):
                st.markdown(f"**{i+1}.** {label}")

        with c2:
            st.markdown("#### Consonants (34)")
            for i, label in enumerate(CONSONANT_LABELS):
                st.markdown(f"**{i+1}.** {label}")


if __name__ == "__main__":
    main()
