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
    page_title="BrainCare AI | 3D Neuro Diagnostics",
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
# 3D Brain & Deep Dark UI Styling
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
        background:
            radial-gradient(circle at 15% 10%, rgba(37, 99, 235, 0.24) 0%, transparent 40%),
            radial-gradient(circle at 85% 15%, rgba(14, 165, 233, 0.20) 0%, transparent 42%),
            linear-gradient(180deg, #050a14 0%, #071122 50%, #040811 100%);
    }

    .block-container {
        max-width: 1260px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar 3D styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091326 0%, #060d1a 100%) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.18) !important;
    }

    .side-card-3d {
        background: linear-gradient(145deg, rgba(20, 38, 70, 0.85), rgba(9, 17, 34, 0.95));
        border: 1px solid rgba(125, 211, 252, 0.22);
        border-radius: 18px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow:
            0 12px 24px rgba(0, 0, 0, 0.55),
            inset 0 1px 0 rgba(255, 255, 255, 0.12);
    }

    .side-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #7dd3fc;
        margin-bottom: 8px;
    }

    .side-item {
        font-size: 0.84rem;
        color: #cbd5e1;
        margin: 6px 0;
        display: flex;
        justify-content: space-between;
    }

    /* Full-width 3D Hero Header */
    .hero-3d {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 28px;
        background: linear-gradient(125deg, #0d1f3c 0%, #132e5c 52%, #091830 100%);
        border: 1px solid rgba(125, 211, 252, 0.30);
        border-radius: 26px;
        padding: 32px 38px;
        margin-bottom: 24px;
        box-shadow:
            0 24px 50px rgba(0, 0, 0, 0.65),
            0 0 0 1px rgba(56, 189, 248, 0.12),
            inset 0 1px 1px rgba(255, 255, 255, 0.18);
        overflow: hidden;
    }

    .hero-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #7dd3fc;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-bottom: 12px;
    }

    .hero-3d h1 {
        margin: 0;
        font-size: 2.55rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.02em;
        text-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
    }

    .hero-3d h1 span {
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-3d p {
        margin: 10px 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
        max-width: 680px;
        line-height: 1.6;
    }

    /* 3D Layered Brain Stage */
    .brain-stage-3d {
        position: relative;
        width: 170px;
        height: 150px;
        perspective: 900px;
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .brain-glow-floor {
        position: absolute;
        bottom: 6px;
        width: 126px;
        height: 24px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(56, 189, 248, 0.55) 0%, rgba(37, 99, 235, 0.15) 55%, transparent 75%);
        filter: blur(5px);
        animation: pulseFloor 3.5s ease-in-out infinite;
    }

    @keyframes pulseFloor {
        0%, 100% { transform: scale(0.95); opacity: 0.75; }
        50% { transform: scale(1.08); opacity: 1; }
    }

    @keyframes floatTilt3d {
        0%   { transform: rotateY(-22deg) rotateX(10deg) translateY(0px); }
        50%  { transform: rotateY(22deg) rotateX(-8deg) translateY(-6px); }
        100% { transform: rotateY(-22deg) rotateX(10deg) translateY(0px); }
    }

    .brain-assembly-3d {
        position: relative;
        width: 136px;
        height: 112px;
        transform-style: preserve-3d;
        animation: floatTilt3d 6.5s ease-in-out infinite;
    }

    .brain-lobe {
        position: absolute;
        top: 6px;
        width: 66px;
        height: 82px;
        border-radius: 46% 46% 38% 42%;
        background:
            radial-gradient(circle at 30% 25%, rgba(186, 230, 253, 0.75), rgba(56, 189, 248, 0.35) 45%, rgba(29, 78, 216, 0.55) 100%);
        border: 1.5px solid rgba(186, 230, 253, 0.75);
        box-shadow:
            0 12px 24px rgba(2, 132, 199, 0.45),
            inset 0 3px 10px rgba(255, 255, 255, 0.45),
            inset -6px -8px 14px rgba(15, 23, 42, 0.65);
        overflow: hidden;
    }

    .brain-lobe::before {
        content: "";
        position: absolute;
        inset: 8px;
        border-radius: 42%;
        background: repeating-radial-gradient(
            circle at 40% 40%,
            rgba(255, 255, 255, 0.22) 0px,
            rgba(255, 255, 255, 0.22) 3px,
            transparent 3px,
            transparent 9px
        );
        opacity: 0.75;
    }

    .lobe-left {
        left: 4px;
        transform: translateZ(16px) rotateY(14deg) rotateZ(-6deg);
    }

    .lobe-right {
        right: 4px;
        transform: translateZ(10px) rotateY(-14deg) rotateZ(6deg) scaleX(-1);
        background:
            radial-gradient(circle at 30% 25%, rgba(199, 210, 254, 0.72), rgba(99, 102, 241, 0.38) 48%, rgba(30, 58, 138, 0.6) 100%);
    }

    .cerebellum-3d {
        position: absolute;
        bottom: 6px;
        left: 50%;
        width: 56px;
        height: 26px;
        border-radius: 14px 14px 22px 22px;
        background: linear-gradient(145deg, rgba(125, 211, 252, 0.45), rgba(30, 64, 175, 0.65));
        border: 1px solid rgba(147, 197, 253, 0.6);
        transform: translateX(-50%) translateZ(4px);
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.45);
    }

    .scan-ring-3d {
        position: absolute;
        top: 50%;
        left: 50%;
        width: 154px;
        height: 54px;
        border-radius: 50%;
        border: 1.5px dashed rgba(125, 211, 252, 0.65);
        transform: translate(-50%, -48%) rotateX(72deg) rotateZ(0deg);
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.35);
        animation: ringSpin 8s linear infinite;
        pointer-events: none;
    }

    @keyframes ringSpin {
        0%   { transform: translate(-50%, -48%) rotateX(72deg) rotateZ(0deg); }
        100% { transform: translate(-50%, -48%) rotateX(72deg) rotateZ(360deg); }
    }

    /* Elevated 3D Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(160deg, rgba(16, 30, 56, 0.92), rgba(8, 16, 32, 0.96)) !important;
        border: 1px solid rgba(125, 211, 252, 0.20) !important;
        border-radius: 22px !important;
        padding: 18px 20px !important;
        box-shadow:
            0 20px 40px rgba(0, 0, 0, 0.55),
            inset 0 1px 0 rgba(255, 255, 255, 0.10) !important;
        transition: transform 0.22s ease, border-color 0.22s ease;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-3px);
        border-color: rgba(56, 189, 248, 0.42) !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: rgba(11, 22, 43, 0.85) !important;
        border: 1.5px dashed rgba(56, 189, 248, 0.42) !important;
        border-radius: 16px !important;
    }

    .card-title-3d {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 12px;
    }

    .result-box-3d {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.35), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(125, 211, 252, 0.25);
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12);
    }

    .result-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
    }

    .result-name {
        font-size: 1.38rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
    }

    .badge-ok {
        background: rgba(34, 197, 94, 0.18);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.4);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .badge-warn {
        background: rgba(248, 113, 113, 0.18);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.4);
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .conf-big {
        font-size: 1.1rem;
        font-weight: 800;
        color: #38bdf8;
        margin-top: 6px;
    }

    .result-desc {
        color: #cbd5e1;
        font-size: 0.9rem;
        line-height: 1.55;
        margin-bottom: 16px;
    }

    .prob-item {
        margin-bottom: 11px;
    }

    .prob-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 5px;
    }

    .prob-track {
        width: 100%;
        height: 9px;
        background: rgba(15, 23, 42, 0.95);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 999px;
        overflow: hidden;
    }

    .prob-bar {
        height: 100%;
        background: linear-gradient(90deg, #2563eb, #38bdf8, #818cf8);
        border-radius: 999px;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.55);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(155deg, rgba(16, 30, 56, 0.9), rgba(8, 16, 32, 0.95));
        border: 1px solid rgba(125, 211, 252, 0.22);
        border-radius: 18px;
        padding: 16px 20px;
        box-shadow:
            0 14px 28px rgba(0, 0, 0, 0.45),
            inset 0 1px 0 rgba(255, 255, 255, 0.10);
    }

    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    .footer-3d {
        text-align: center;
        color: #94a3b8;
        font-size: 0.84rem;
        margin-top: 24px;
        padding: 14px;
        border-radius: 14px;
        background: rgba(10, 20, 38, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.14);
    }

    @media (max-width: 820px) {
        .hero-3d {
            flex-direction: column;
            text-align: center;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="side-card-3d">
            <div class="side-title">🧠 Model Architecture</div>
            <div class="side-item"><span>Backbone</span><strong>ResNet50</strong></div>
            <div class="side-item"><span>Input Size</span><strong>224 × 224 RGB</strong></div>
            <div class="side-item"><span>Classes</span><strong>4 Categories</strong></div>
            <div class="side-item"><span>Test Accuracy</span><strong>95.90%</strong></div>
        </div>
        <div class="side-card-3d">
            <div class="side-title">🎯 Detectable Classes</div>
            <div class="side-item"><span>• Glioma</span><span>Tumor</span></div>
            <div class="side-item"><span>• Meningioma</span><span>Tumor</span></div>
            <div class="side-item"><span>• Pituitary</span><span>Tumor</span></div>
            <div class="side-item"><span>• No Tumor</span><span>Normal</span></div>
        </div>
        <div class="side-card-3d">
            <div class="side-title">⚠️ Clinical Notice</div>
            <p style="font-size:0.8rem;color:#94a3b8;margin:0;line-height:1.5;">
                For educational and research demonstration only. Not for medical diagnosis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# Full-Width 3D Brain Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-3d">
        <div>
            <div class="hero-pill">3D NEURO IMAGING SUITE • RESNET50</div>
            <h1>BrainCare <span>AI</span></h1>
            <p>
                Upload a brain MRI scan to classify <strong>Glioma</strong>, <strong>Meningioma</strong>,
                <strong>Pituitary Tumor</strong>, or <strong>No Tumor</strong> with real-time probability scores.
            </p>
        </div>
        <div class="brain-stage-3d" aria-hidden="true">
            <div class="brain-glow-floor"></div>
            <div class="scan-ring-3d"></div>
            <div class="brain-assembly-3d">
                <div class="brain-lobe lobe-left"></div>
                <div class="brain-lobe lobe-right"></div>
                <div class="cerebellum-3d"></div>
            </div>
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
        st.markdown('<div class="card-title-3d">📤 Upload Brain MRI Scan</div>', unsafe_allow_html=True)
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
            st.caption("Accepted formats: JPG, JPEG, PNG • Preprocessed automatically to 224×224")

with right:
    with st.container(border=True):
        st.markdown('<div class="card-title-3d">🔬 3D Diagnostic Prediction</div>', unsafe_allow_html=True)

        if not uploaded:
            st.info("Upload a brain MRI scan on the left to run inference and see class probabilities.")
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
            badge_cls = "badge-ok" if cls == "notumor" else "badge-warn"

            st.markdown(
                f"""
                <div class="result-box-3d">
                    <div class="result-head">
                        <p class="result-name">{title}</p>
                        <span class="{badge_cls}">{badge}</span>
                    </div>
                    <div class="conf-big">Confidence: {probs[idx] * 100:.2f}%</div>
                </div>
                <p class="result-desc">{desc}</p>
                """,
                unsafe_allow_html=True,
            )

            for i in np.argsort(probs)[::-1]:
                pct = float(probs[i]) * 100.0
                st.markdown(
                    f"""
                    <div class="prob-item">
                        <div class="prob-labels">
                            <span>{CLASS_NAMES[i].capitalize()}</span>
                            <span>{pct:.2f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-bar" style="width:{min(pct, 100.0):.2f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ---------------------------------------------------------
# Model Performance Section
# ---------------------------------------------------------
st.markdown("### 📊 Model Evaluation & Benchmark")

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
    <div class="footer-3d">
        BrainCare AI • 3D Neuro Imaging & Deep Learning MRI Classification • Fine-Tuned ResNet50
    </div>
    """,
    unsafe_allow_html=True,
)
