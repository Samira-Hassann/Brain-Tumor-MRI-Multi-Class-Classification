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
# Clean Bento Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #18181b;
    }

    .stApp {
        background-color: #f4f6f9;
    }

    .block-container {
        max-width: 1140px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Slim top bar */
    .navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e4e7ec;
        border-radius: 14px;
        padding: 14px 22px;
        margin-bottom: 20px;
    }

    .brand-group {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .brand-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #111827;
        margin: 0;
    }

    .brand-sub {
        font-size: 0.82rem;
        color: #6b7280;
        margin: 0;
    }

    .model-tag {
        background: #eef2ff;
        color: #3730a3;
        border: 1px solid #c7d2fe;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 8px;
    }

    /* Uniform cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border: 1px solid #e4e7ec !important;
        border-radius: 14px !important;
        padding: 6px 8px;
    }

    .result-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .result-pill.ok {
        background: #ecfdf3;
        color: #067647;
        border: 1px solid #abefc6;
    }

    .result-pill.warn {
        background: #fef3f2;
        color: #b42318;
        border: 1px solid #fecdca;
    }

    .result-name {
        font-size: 1.35rem;
        font-weight: 700;
        color: #111827;
        margin: 0 0 6px 0;
    }

    .result-copy {
        font-size: 0.9rem;
        color: #4b5563;
        line-height: 1.5;
        margin-bottom: 14px;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e4e7ec;
        border-radius: 12px;
        padding: 12px 16px;
    }

    .notice-bar {
        background: #ffffff;
        border: 1px solid #e4e7ec;
        border-left: 4px solid #d97706;
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 0.84rem;
        color: #374151;
        margin-top: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Top bar
st.markdown(
    """
    <div class="navbar">
        <div class="brand-group">
            <span style="font-size:1.5rem;">🧠</span>
            <div>
                <p class="brand-title">BrainCare AI</p>
                <p class="brand-sub">Brain MRI Tumor Classification • Glioma, Meningioma, Pituitary, No Tumor</p>
            </div>
        </div>
        <span class="model-tag">ResNet50 • 95.90% Acc</span>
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
# Main Grid (Upload + Prediction)
# ---------------------------------------------------------
col_upload, col_result = st.columns(2, gap="medium")

with col_upload:
    with st.container(border=True):
        st.markdown("#### 1. Upload MRI Scan")
        st.caption("Accepted formats: JPG, JPEG, PNG")
        uploaded = st.file_uploader(
            "Upload MRI scan",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded:
            img = Image.open(uploaded)
            st.image(
                img,
                caption=f"{uploaded.name} ({img.size[0]}×{img.size[1]})",
                use_container_width=True,
            )

with col_result:
    with st.container(border=True):
        st.markdown("#### 2. Prediction & Probabilities")
        if not uploaded:
            st.caption("Upload a scan on the left to inspect the classification output.")
        else:
            try:
                with st.spinner("Running inference..."):
                    probs = predict(uploaded.getvalue())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not analyze this image: {exc}")
                st.stop()

            idx = int(np.argmax(probs))
            cls = CLASS_NAMES[idx]
            title, badge, desc = CLASS_INFO[cls]
            pill_cls = "ok" if cls == "notumor" else "warn"

            st.markdown(f'<span class="result-pill {pill_cls}">{badge}</span>', unsafe_allow_html=True)
            st.markdown(f'<p class="result-name">{title} ({probs[idx] * 100:.2f}%)</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="result-copy">{desc}</p>', unsafe_allow_html=True)

            st.divider()
            for i in np.argsort(probs)[::-1]:
                st.progress(float(probs[i]), text=f"{CLASS_NAMES[i]}: {probs[i] * 100:.2f}%")

# ---------------------------------------------------------
# Evaluation Section
# ---------------------------------------------------------
st.markdown("### Evaluation Summary")

m1, m2, m3 = st.columns(3, gap="medium")
m1.metric("Test Accuracy", "95.90%")
m2.metric("Macro F1-Score", "0.9579")
m3.metric("Test Loss", "0.3566")

st.write("")
with st.container(border=True):
    t1, t2 = st.tabs(["Model Benchmark", "ResNet50 Class Metrics"])
    with t1:
        st.dataframe(BENCHMARK, use_container_width=True, hide_index=True)
    with t2:
        st.dataframe(METRICS, use_container_width=True, hide_index=True)

st.markdown(
    """
    <div class="notice-bar">
        <strong>Disclaimer:</strong> Educational and research use only. Not intended for clinical diagnosis or medical decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
