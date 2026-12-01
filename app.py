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
    page_title="BrainCare AI | MRI Diagnostics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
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
        "Glioma Tumor",
        "Tumor Detected",
        "A tumor that occurs in the brain and spinal cord, originating from glial cells.",
    ),
    "meningioma": (
        "Meningioma Tumor",
        "Tumor Detected",
        "A typically slow-growing tumor arising from the meninges, the membranes surrounding the brain and spinal cord.",
    ),
    "notumor": (
        "No Tumor (Normal)",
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
# Clinical Modern Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top right, #eef6ff 0%, #f8fafc 45%, #f1f5f9 100%);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    .top-banner {
        background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 58%, #0284c7 100%);
        border-radius: 22px;
        padding: 32px 36px;
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 18px 36px -14px rgba(15, 23, 42, 0.28);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }

    .top-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #e0f2fe;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .top-banner h1 {
        margin: 0;
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
    }

    .top-banner h1 span {
        color: #7dd3fc;
    }

    .top-banner p {
        margin: 10px 0 0;
        color: #cbd5e1;
        font-size: 1rem;
        max-width: 760px;
        line-height: 1.55;
    }

    .section-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 28px 0 14px;
    }

    .section-header h2 {
        margin: 0;
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.01em;
    }

    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.02em;
        margin-bottom: 12px;
    }

    .status-chip.ok {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
    }

    .status-chip.warn {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }

    .diag-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        margin: 4px 0 8px;
    }

    .diag-desc {
        color: #475569;
        font-size: 0.96rem;
        line-height: 1.6;
        margin-bottom: 18px;
    }

    .prob-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 14px 16px;
        margin-top: 8px;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }

    .disclaimer-box {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 5px solid #f59e0b;
        color: #78350f;
        border-radius: 14px;
        padding: 14px 18px;
        font-size: 0.9rem;
        line-height: 1.55;
        margin-top: 24px;
    }

    .footer-note {
        text-align: center;
        color: #64748b;
        font-size: 0.84rem;
        margin-top: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="top-banner">
        <div class="top-pill">Neural Imaging Assistant • ResNet50</div>
        <h1>BrainCare <span>AI</span></h1>
        <p>
            Upload a brain MRI scan to classify <strong>Glioma</strong>, <strong>Meningioma</strong>,
            <strong>Pituitary Tumor</strong>, or <strong>No Tumor</strong> with real-time class probability breakdowns.
        </p>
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
        st.markdown("### 📤 MRI Scan Input")
        uploaded = st.file_uploader(
            "Upload MRI scan",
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
            st.caption("Supported formats: JPG, JPEG, PNG • Standard 224×224 preprocessing applied")

with right:
    with st.container(border=True):
        st.markdown("### 🔬 Diagnostic Prediction")
        if not uploaded:
            st.info("Upload an MRI image on the left to run inference and view class probabilities.")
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
            chip_cls = "ok" if cls == "notumor" else "warn"
            chip_icon = "✓" if cls == "notumor" else "!"

            st.markdown(
                f'<span class="status-chip {chip_cls}">{chip_icon} {badge}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="diag-title">{title}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="diag-desc">{desc}</div>', unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            m1.metric("Top Prediction", cls.upper())
            m2.metric("Confidence Score", f"{probs[idx] * 100:.2f}%")

            st.markdown('<div class="prob-box">', unsafe_allow_html=True)
            st.markdown("**Class Probability Distribution**")
            for i in np.argsort(probs)[::-1]:
                st.progress(float(probs[i]), text=f"{CLASS_NAMES[i].capitalize()} — {probs[i] * 100:.2f}%")
            st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Model Performance Section
# ---------------------------------------------------------
st.markdown(
    """
    <div class="section-header">
        <h2>📊 Model Evaluation & Benchmark</h2>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
c1.metric("Test Accuracy", "95.90%")
c2.metric("Macro F1-Score", "0.9579")
c3.metric("Test Loss", "0.3566")

st.write("")
tab1, tab2 = st.tabs(["🏆 Architecture Benchmark", "📈 Per-Class Metrics (ResNet50)"])

with tab1:
    st.caption("Comparison across evaluated deep learning models on the held-out test set.")
    st.dataframe(BENCHMARK, use_container_width=True, hide_index=True)

with tab2:
    st.caption("Precision, recall, F1-score, and support per tumor/normal category.")
    st.dataframe(METRICS, use_container_width=True, hide_index=True)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>⚠️ Medical Disclaimer:</strong> This application is intended strictly for educational
        and research demonstration purposes. It does not provide medical advice or clinical diagnosis.
    </div>
    <div class="footer-note">
        BrainCare AI • Deep Learning MRI Classification • Fine-Tuned ResNet50
    </div>
    """,
    unsafe_allow_html=True,
)
