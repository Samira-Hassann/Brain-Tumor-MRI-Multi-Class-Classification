import io
import os
import zipfile

import gdown
import numpy as np
import pandas as pd
import streamlit as st

# Reduce TensorFlow log noise / memory on small servers
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from tensorflow.keras.applications.resnet50 import preprocess_input  # noqa: E402

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="BrainCare AI",
    page_icon="🧠",
    layout="wide",
)

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_LOCAL_PATH = "ResNet50_best.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_INFO = {
    "glioma": (
        "Glioma",
        "Tumor Detected",
        "A tumor that occurs in the brain and spinal cord, originating from glial cells.",
    ),
    "meningioma": (
        "Meningioma",
        "Tumor Detected",
        "A typically slow-growing tumor arising from the meninges, the membranes surrounding the brain and spinal cord.",
    ),
    "notumor": (
        "No Tumor",
        "Normal Scan",
        "No distinct brain tumor pattern detected in the MRI scan.",
    ),
    "pituitary": (
        "Pituitary Tumor",
        "Tumor Detected",
        "Abnormal growth in the pituitary gland, often affecting hormone regulation.",
    ),
}

BENCHMARK = pd.DataFrame([
    {"Model": "ResNet50 (Deployed)", "Test Accuracy": "95.90%", "Test Loss": 0.3566, "Macro F1": 0.9579, "Params": "24,114,308"},
    {"Model": "EfficientNetB0", "Test Accuracy": "95.33%", "Test Loss": 0.3429, "Macro F1": 0.9520, "Params": "~5.3M"},
    {"Model": "DenseNet121", "Test Accuracy": "94.89%", "Test Loss": 0.4011, "Macro F1": 0.9479, "Params": "~8.0M"},
    {"Model": "Custom CNN (Scratch)", "Test Accuracy": "81.44%", "Test Loss": 0.7775, "Macro F1": 0.8051, "Params": "4,276,740"},
])

METRICS = pd.DataFrame([
    {"Class": "glioma", "Precision": 0.9970, "Recall": 0.8575, "F1-Score": 0.9220, "Support": 386},
    {"Class": "meningioma", "Precision": 0.9282, "Recall": 0.9749, "F1-Score": 0.9510, "Support": 398},
    {"Class": "notumor", "Precision": 0.9412, "Recall": 1.0000, "F1-Score": 0.9697, "Support": 400},
    {"Class": "pituitary", "Precision": 0.9780, "Recall": 1.0000, "F1-Score": 0.9889, "Support": 400},
])

# ---------------------------------------------------------
# Clean Medical UI Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1e293b;
    }

    .stApp {
        background: linear-gradient(180deg, #dcebfa 0%, #eef5fc 26%, #f5f9fe 100%);
    }

    .block-container {
        max-width: 1120px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    /* Header bar */
    .bc-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 6px 22px 6px;
        flex-wrap: wrap;
        gap: 12px;
    }

    .bc-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .bc-logo-box {
        width: 46px;
        height: 46px;
        border-radius: 14px;
        background: #ffffff;
        border: 1px solid #bfdbfe;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.10);
    }

    .bc-title {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 800;
        color: #173a7a;
        line-height: 1.1;
    }

    .bc-title span {
        color: #2563eb;
    }

    .bc-sub {
        margin: 3px 0 0 0;
        font-size: 0.82rem;
        color: #475569;
        font-weight: 500;
    }

    .bc-tagline {
        font-size: 0.92rem;
        font-weight: 600;
        color: #2b547e;
    }

    /* Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff !important;
        border: 1px solid #dbeafe !important;
        border-radius: 22px !important;
        padding: 16px 18px !important;
        box-shadow: 0 10px 28px rgba(23, 58, 122, 0.06) !important;
    }

    .card-pill-title {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 0.84rem;
        font-weight: 700;
        padding: 6px 14px;
        border-radius: 999px;
        margin-bottom: 14px;
    }

    .diag-row {
        display: flex;
        align-items: center;
        gap: 14px;
        background: #f0f7ff;
        border: 1px solid #dbeafe;
        border-radius: 16px;
        padding: 12px 16px;
        margin-bottom: 14px;
    }

    .diag-badge-icon {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        font-weight: 800;
        flex-shrink: 0;
    }

    .diag-badge-icon.ok {
        background: #dcfce7;
        color: #15803d;
    }

    .diag-badge-icon.warn {
        background: #dbeafe;
        color: #1d4ed8;
    }

    .diag-main-name {
        font-size: 1.35rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0;
        line-height: 1.2;
    }

    .diag-status-text {
        font-size: 0.78rem;
        font-weight: 700;
        margin-top: 2px;
    }

    .diag-status-text.ok {
        color: #15803d;
    }

    .diag-status-text.warn {
        color: #b91c1c;
    }

    .conf-line {
        display: flex;
        align-items: baseline;
        gap: 8px;
        margin-bottom: 10px;
    }

    .conf-label {
        font-size: 0.9rem;
        font-weight: 600;
        color: #475569;
    }

    .conf-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #1d4ed8;
    }

    .diag-desc {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.55;
        margin-bottom: 16px;
    }

    .prob-grid-item {
        margin-bottom: 10px;
    }

    .prob-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.83rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 4px;
    }

    .prob-track {
        width: 100%;
        height: 7px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
    }

    .prob-fill {
        height: 100%;
        background: linear-gradient(90deg, #3b82f6, #1d4ed8);
        border-radius: 999px;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 16px;
        padding: 14px 18px;
        box-shadow: 0 6px 18px rgba(23, 58, 122, 0.05);
    }

    .bc-footer {
        text-align: center;
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 22px;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
    <div class="bc-header">
        <div class="bc-brand">
            <div class="bc-logo-box">🧠</div>
            <div>
                <h1 class="bc-title">BrainCare <span>AI</span></h1>
                <p class="bc-sub">Scan • Detect • Analyze</p>
            </div>
        </div>
        <div class="bc-tagline">Clear Insight • Faster Review</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
def _is_valid_keras_file(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 0 and zipfile.is_zipfile(path)


@st.cache_resource(show_spinner="Downloading & loading the model (first run only)...")
def load_model():
    if not _is_valid_keras_file(MODEL_LOCAL_PATH):
        if os.path.exists(MODEL_LOCAL_PATH):
            os.remove(MODEL_LOCAL_PATH)
        gdown.download(id=MODEL_FILE_ID, output=MODEL_LOCAL_PATH, quiet=False)

    if not _is_valid_keras_file(MODEL_LOCAL_PATH):
        raise RuntimeError(
            "Could not download a valid model file from Google Drive. "
            "Make sure sharing is set to 'Anyone with the link'."
        )
    return tf.keras.models.load_model(MODEL_LOCAL_PATH, compile=False)


try:
    model = load_model()
except Exception as exc:  # noqa: BLE001
    st.error(f"Error loading model: {exc}")
    st.info(
        "If the message mentions Keras/TensorFlow versions, set the TensorFlow "
        "version in requirements.txt to the same one used for training."
    )
    st.stop()


# ---------------------------------------------------------
# Inference
# ---------------------------------------------------------
def prepare_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
    return preprocess_input(arr)


@st.cache_data(show_spinner=False, max_entries=20)
def predict(image_bytes: bytes):
    img = Image.open(io.BytesIO(image_bytes))
    return model.predict(prepare_image(img), verbose=0)[0]


# ---------------------------------------------------------
# Main Workspace
# ---------------------------------------------------------
left, right = st.columns([1, 1.15], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="card-pill-title">🖼️ MRI Scan Input</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose MRI image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded:
            img = Image.open(uploaded)
            st.image(
                img,
                caption=f"{uploaded.name} • {img.size[0]} × {img.size[1]} px",
                use_container_width=True,
            )
        else:
            st.caption("Upload a JPG, JPEG, or PNG brain MRI scan to begin analysis.")

with right:
    with st.container(border=True):
        st.markdown('<div class="card-pill-title">✨ Analysis Result</div>', unsafe_allow_html=True)

        if not uploaded:
            st.info("Upload a brain MRI scan on the left to view the prediction and class probabilities.")
        else:
            try:
                with st.spinner("Analyzing MRI scan..."):
                    probs = predict(uploaded.getvalue())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not analyze this image: {exc}")
                st.stop()

            idx = int(np.argmax(probs))
            cls = CLASS_NAMES[idx]
            title, badge, desc = CLASS_INFO[cls]
            tone = "ok" if cls == "notumor" else "warn"
            icon = "✓" if cls == "notumor" else "🧠"

            st.markdown(
                f"""
                <div class="diag-row">
                    <div class="diag-badge-icon {tone}">{icon}</div>
                    <div>
                        <p class="diag-main-name">{title}</p>
                        <div class="diag-status-text {tone}">{badge}</div>
                    </div>
                </div>
                <div class="conf-line">
                    <span class="conf-label">Confidence:</span>
                    <span class="conf-val">{probs[idx] * 100:.1f}%</span>
                </div>
                <p class="diag-desc">{desc}</p>
                """,
                unsafe_allow_html=True,
            )

            sorted_indices = np.argsort(probs)[::-1]
            c_left, c_right = st.columns(2, gap="medium")
            for pos, i in enumerate(sorted_indices):
                target_col = c_left if pos % 2 == 0 else c_right
                pct = float(probs[i]) * 100.0
                label = CLASS_NAMES[i].capitalize()
                with target_col:
                    st.markdown(
                        f"""
                        <div class="prob-grid-item">
                            <div class="prob-meta">
                                <span>{label}</span>
                                <span>{pct:.1f}%</span>
                            </div>
                            <div class="prob-track">
                                <div class="prob-fill" style="width: {min(pct, 100.0):.2f}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# ---------------------------------------------------------
# Model Performance Section
# ---------------------------------------------------------
st.markdown("### Model Performance")
c1, c2, c3 = st.columns(3, gap="medium")
c1.metric("Test Accuracy", "95.90%")
c2.metric("Macro F1-Score", "0.9579")
c3.metric("Test Loss", "0.3566")

st.write("")
with st.container(border=True):
    tab1, tab2 = st.tabs(["🏆 Model Benchmark", "📈 ResNet50 Per-Class Metrics"])
    with tab1:
        st.caption("Comparison of the evaluated architectures on the test dataset.")
        st.dataframe(BENCHMARK, use_container_width=True, hide_index=True)
    with tab2:
        st.caption("Per-class precision, recall, F1-score, and support.")
        st.dataframe(METRICS, use_container_width=True, hide_index=True)

st.markdown(
    """
    <div class="bc-footer">
        <strong>For education and research demonstration only.</strong> BrainCare AI does not provide medical
        diagnosis or clinical advice; always consult a qualified healthcare professional.
    </div>
    """,
    unsafe_allow_html=True,
)
