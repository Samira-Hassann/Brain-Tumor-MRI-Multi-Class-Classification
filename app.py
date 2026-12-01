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
    initial_sidebar_state="expanded",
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
# Clean & Balanced Styling (No broken tables or noisy boxes)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #071120 0%, #0b192e 55%, #07101d 100%);
        color: #f1f5f9;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    /* Clean Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #091526 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.16) !important;
    }

    /* Wide Hero Header */
    .bc-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        background: linear-gradient(120deg, #0f2544 0%, #163663 60%, #0d203b 100%);
        border: 1px solid rgba(125, 211, 252, 0.25);
        border-radius: 22px;
        padding: 28px 34px;
        margin-bottom: 22px;
        box-shadow: 0 18px 38px rgba(0, 0, 0, 0.38);
    }

    .bc-tag {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }

    .bc-hero h1 {
        margin: 0;
        font-size: 2.35rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
    }

    .bc-hero h1 span {
        color: #38bdf8;
    }

    .bc-hero p {
        margin: 8px 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
        max-width: 680px;
        line-height: 1.55;
    }

    .brain-svg-wrap {
        flex-shrink: 0;
        width: 118px;
        height: 118px;
        border-radius: 22px;
        background: rgba(7, 17, 32, 0.45);
        border: 1px solid rgba(125, 211, 252, 0.25);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12);
    }

    /* Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #0e1e36 !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 18px !important;
        padding: 16px 18px !important;
    }

    .res-box {
        background: #132847;
        border: 1px solid rgba(125, 211, 252, 0.2);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }

    .res-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
    }

    .res-title {
        margin: 0;
        font-size: 1.32rem;
        font-weight: 800;
        color: #ffffff;
    }

    .res-conf {
        margin-top: 4px;
        font-size: 1rem;
        font-weight: 700;
        color: #38bdf8;
    }

    .res-desc {
        color: #cbd5e1;
        font-size: 0.88rem;
        line-height: 1.55;
        margin-bottom: 14px;
    }

    .tag-ok {
        background: rgba(34, 197, 94, 0.16);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.35);
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }

    .tag-warn {
        background: rgba(248, 113, 113, 0.16);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.35);
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }

    .p-row {
        margin-bottom: 10px;
    }

    .p-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.84rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 4px;
    }

    .p-track {
        width: 100%;
        height: 8px;
        background: #081221;
        border-radius: 999px;
        overflow: hidden;
    }

    .p-fill {
        height: 100%;
        background: linear-gradient(90deg, #2563eb, #38bdf8);
        border-radius: 999px;
    }

    div[data-testid="stMetric"] {
        background: #0e1e36;
        border: 1px solid rgba(148, 163, 184, 0.18);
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

    .bc-note {
        text-align: center;
        color: #94a3b8;
        font-size: 0.82rem;
        margin-top: 22px;
        padding: 12px;
        border-radius: 12px;
        background: #0e1e36;
        border: 1px solid rgba(148, 163, 184, 0.14);
    }

    @media (max-width: 820px) {
        .bc-hero {
            flex-direction: column;
            text-align: center;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Sidebar (Clean & Simple)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧠 BrainCare AI")
    st.caption("Fine-tuned ResNet50 for Brain MRI Classification")
    st.divider()
    st.markdown("**Model Details**")
    st.write("- **Architecture:** ResNet50")
    st.write("- **Input Size:** 224 × 224 RGB")
    st.write("- **Classes:** Glioma, Meningioma, Pituitary, No Tumor")
    st.write("- **Test Accuracy:** 95.90%")
    st.divider()
    st.caption("For educational and research demonstration only. Not a substitute for medical diagnosis.")

# ---------------------------------------------------------
# Wide Hero Header with Clean Brain SVG
# ---------------------------------------------------------
st.markdown(
    """
    <div class="bc-hero">
        <div>
            <div class="bc-tag">RESNET50 • BRAIN MRI CLASSIFIER</div>
            <h1>BrainCare <span>AI</span></h1>
            <p>
                Upload a brain MRI scan to classify <strong>Glioma</strong>, <strong>Meningioma</strong>,
                <strong>Pituitary Tumor</strong>, or <strong>No Tumor</strong> with class probability scores.
            </p>
        </div>
        <div class="brain-svg-wrap" aria-hidden="true">
            <svg width="84" height="84" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="brainGrad" x1="10" y1="8" x2="54" y2="56" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#7dd3fc"/>
                        <stop offset="55%" stop-color="#38bdf8"/>
                        <stop offset="100%" stop-color="#2563eb"/>
                    </linearGradient>
                </defs>
                <path d="M32 12C25.5 12 20.5 16.2 19.5 21.8C14.8 22.8 11.5 27 11.5 32.2C11.5 36.8 14.3 40.8 18.4 42.4C19.3 47.6 23.8 51.5 29.3 51.5H32V12Z"
                      fill="url(#brainGrad)" fill-opacity="0.25" stroke="#7dd3fc" stroke-width="2.2" stroke-linejoin="round"/>
                <path d="M32 12C38.5 12 43.5 16.2 44.5 21.8C49.2 22.8 52.5 27 52.5 32.2C52.5 36.8 49.7 40.8 45.6 42.4C44.7 47.6 40.2 51.5 34.7 51.5H32V12Z"
                      fill="url(#brainGrad)" fill-opacity="0.38" stroke="#38bdf8" stroke-width="2.2" stroke-linejoin="round"/>
                <path d="M32 14V50" stroke="#bae6fd" stroke-width="1.8" stroke-linecap="round"/>
                <path d="M21 27C24.5 27 26.5 29.5 28.5 29.5" stroke="#e0f2fe" stroke-width="1.6" stroke-linecap="round"/>
                <path d="M18.5 35C22.5 35 25 37.5 28.5 37.5" stroke="#e0f2fe" stroke-width="1.6" stroke-linecap="round"/>
                <path d="M43 27C39.5 27 37.5 29.5 35.5 29.5" stroke="#e0f2fe" stroke-width="1.6" stroke-linecap="round"/>
                <path d="M45.5 35C41.5 35 39 37.5 35.5 37.5" stroke="#e0f2fe" stroke-width="1.6" stroke-linecap="round"/>
            </svg>
        </div>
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
        st.subheader("Upload MRI Scan")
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
            st.caption("JPG • JPEG • PNG")

with right:
    with st.container(border=True):
        st.subheader("Analysis Result")

        if not uploaded:
            st.info("Upload a brain MRI image on the left to see the classification here.")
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
            tag_cls = "tag-ok" if cls == "notumor" else "tag-warn"

            st.markdown(
                f"""
                <div class="res-box">
                    <div class="res-top">
                        <p class="res-title">{title}</p>
                        <span class="{tag_cls}">{badge}</span>
                    </div>
                    <div class="res-conf">Confidence: {probs[idx] * 100:.2f}%</div>
                </div>
                <p class="res-desc">{desc}</p>
                """,
                unsafe_allow_html=True,
            )

            for i in np.argsort(probs)[::-1]:
                pct = float(probs[i]) * 100.0
                st.markdown(
                    f"""
                    <div class="p-row">
                        <div class="p-head">
                            <span>{CLASS_NAMES[i].capitalize()}</span>
                            <span>{pct:.2f}%</span>
                        </div>
                        <div class="p-track">
                            <div class="p-fill" style="width:{min(pct, 100.0):.2f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------
# Model Performance Section
# ---------------------------------------------------------
st.markdown("## Model Performance")

c1, c2, c3 = st.columns(3, gap="medium")
c1.metric("Test Accuracy", "95.90%")
c2.metric("Macro F1-Score", "0.9579")
c3.metric("Test Loss", "0.3566")

st.write("")
tab1, tab2 = st.tabs(["🏆 Model Benchmark", "📈 ResNet50 Per-Class Metrics"])
with tab1:
    st.caption("Comparison of the evaluated architectures on the test dataset.")
    st.dataframe(BENCHMARK, use_container_width=True, hide_index=True)
with tab2:
    st.caption("Per-class precision, recall, F1-score, and support.")
    st.dataframe(METRICS, use_container_width=True, hide_index=True)

st.markdown(
    """
    <div class="bc-note">
        <strong>Medical Disclaimer:</strong> This application is for educational and research demonstration only.
        It is not a substitute for professional medical diagnosis, clinical evaluation, or medical advice.
    </div>
    """,
    unsafe_allow_html=True,
)
