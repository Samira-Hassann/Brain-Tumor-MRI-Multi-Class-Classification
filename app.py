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
# Sleek Dark UI Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #f1f5f9;
    }

    .stApp {
        background: radial-gradient(circle at 50% -10%, #13294b 0%, #070e1a 55%, #050a12 100%);
    }

    .block-container {
        max-width: 1080px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Hero header */
    .hero-wrap {
        text-align: center;
        padding: 12px 16px 26px 16px;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        color: #7dd3fc;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 5px 14px;
        border-radius: 999px;
        margin-bottom: 14px;
        letter-spacing: 0.04em;
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 auto 10px auto;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }

    .hero-title span {
        color: #38bdf8;
    }

    .hero-sub {
        color: #94a3b8;
        font-size: 0.98rem;
        max-width: 640px;
        margin: 0 auto;
        line-height: 1.6;
    }

    /* Dark cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(13, 23, 42, 0.82) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 20px !important;
        padding: 18px 20px !important;
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.45) !important;
    }

    /* File uploader dark polish */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(15, 29, 54, 0.75) !important;
        border: 1px dashed rgba(56, 189, 248, 0.35) !important;
        border-radius: 14px !important;
    }

    .card-head {
        font-size: 1rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 12px;
    }

    .pred-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        background: rgba(15, 29, 54, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }

    .pred-title {
        font-size: 1.3rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
    }

    .pred-desc {
        font-size: 0.88rem;
        color: #94a3b8;
        line-height: 1.55;
        margin-bottom: 16px;
    }

    .pill-ok {
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.35);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }

    .pill-warn {
        background: rgba(248, 113, 113, 0.15);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.35);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }

    .prob-row {
        margin-bottom: 11px;
    }

    .prob-top {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 5px;
    }

    .bar-bg {
        width: 100%;
        height: 8px;
        background: rgba(30, 41, 59, 0.95);
        border-radius: 999px;
        overflow: hidden;
    }

    .bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #2563eb, #38bdf8);
        border-radius: 999px;
    }

    div[data-testid="stMetric"] {
        background: rgba(13, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 14px 18px;
    }

    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    .disc-box {
        background: rgba(13, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 12px 16px;
        color: #94a3b8;
        font-size: 0.83rem;
        text-align: center;
        margin-top: 22px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-badge">🧠 Fine-Tuned ResNet50 • Brain MRI Classifier</div>
        <h1 class="hero-title">Analyze brain MRI scans with <span>AI</span></h1>
        <p class="hero-sub">
            Upload an MRI scan to classify Glioma, Meningioma, Pituitary Tumor, or No Tumor with instant probability scores.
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
col_l, col_r = st.columns([1, 1.15], gap="large")

with col_l:
    with st.container(border=True):
        st.markdown('<div class="card-head">Upload MRI Scan</div>', unsafe_allow_html=True)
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
            st.caption("JPG, JPEG, or PNG • Automatically resized to 224×224")

with col_r:
    with st.container(border=True):
        st.markdown('<div class="card-head">Prediction Result</div>', unsafe_allow_html=True)

        if not uploaded:
            st.info("Upload a brain MRI image on the left to run classification.")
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
            pill_cls = "pill-ok" if cls == "notumor" else "pill-warn"

            st.markdown(
                f"""
                <div class="pred-banner">
                    <div>
                        <p class="pred-title">{title}</p>
                        <span style="color:#38bdf8;font-size:0.9rem;font-weight:700;">
                            Confidence: {probs[idx] * 100:.2f}%
                        </span>
                    </div>
                    <span class="{pill_cls}">{badge}</span>
                </div>
                <p class="pred-desc">{desc}</p>
                """,
                unsafe_allow_html=True,
            )

            for i in np.argsort(probs)[::-1]:
                pct = float(probs[i]) * 100.0
                st.markdown(
                    f"""
                    <div class="prob-row">
                        <div class="prob-top">
                            <span>{CLASS_NAMES[i].capitalize()}</span>
                            <span>{pct:.2f}%</span>
                        </div>
                        <div class="bar-bg">
                            <div class="bar-fill" style="width:{min(pct, 100.0):.2f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------
# Evaluation Section
# ---------------------------------------------------------
st.markdown("### Model Evaluation")
m1, m2, m3 = st.columns(3, gap="medium")
m1.metric("Test Accuracy", "95.90%")
m2.metric("Macro F1-Score", "0.9579")
m3.metric("Test Loss", "0.3566")

st.write("")
with st.container(border=True):
    tab1, tab2 = st.tabs(["🏆 Model Benchmark", "📈 ResNet50 Per-Class Metrics"])
    with tab1:
        st.dataframe(BENCHMARK, use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(METRICS, use_container_width=True, hide_index=True)

st.markdown(
    """
    <div class="disc-box">
        For educational and research demonstration only — not a substitute for clinical diagnosis.
    </div>
    """,
    unsafe_allow_html=True,
)
