import base64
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
    {
        "Model": "ResNet50 (Deployed)",
        "Test Accuracy": "95.90%",
        "Test Loss": 0.3566,
        "Macro F1": 0.9579,
        "Params": "24,114,308",
    },
    {
        "Model": "EfficientNetB0",
        "Test Accuracy": "95.33%",
        "Test Loss": 0.3429,
        "Macro F1": 0.9520,
        "Params": "~5.3M",
    },
    {
        "Model": "DenseNet121",
        "Test Accuracy": "94.89%",
        "Test Loss": 0.4011,
        "Macro F1": 0.9479,
        "Params": "~8.0M",
    },
    {
        "Model": "Custom CNN (Scratch)",
        "Test Accuracy": "81.44%",
        "Test Loss": 0.7775,
        "Macro F1": 0.8051,
        "Params": "4,276,740",
    },
])

METRICS = pd.DataFrame([
    {
        "Class": "glioma",
        "Precision": 0.9970,
        "Recall": 0.8575,
        "F1-Score": 0.9220,
        "Support": 386,
    },
    {
        "Class": "meningioma",
        "Precision": 0.9282,
        "Recall": 0.9749,
        "F1-Score": 0.9510,
        "Support": 398,
    },
    {
        "Class": "notumor",
        "Precision": 0.9412,
        "Recall": 1.0000,
        "F1-Score": 0.9697,
        "Support": 400,
    },
    {
        "Class": "pituitary",
        "Precision": 0.9780,
        "Recall": 1.0000,
        "F1-Score": 0.9889,
        "Support": 400,
    },
])


BRAIN_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 210">
<defs>
<radialGradient id="body" cx="38%" cy="28%" r="78%">
<stop offset="0" stop-color="#FFE4F0"/><stop offset=".45" stop-color="#F9A8D4"/>
<stop offset=".8" stop-color="#C084FC"/><stop offset="1" stop-color="#7C3AED"/>
</radialGradient>
<radialGradient id="shade" cx="38%" cy="28%" r="75%">
<stop offset=".5" stop-color="#6D28D9" stop-opacity="0"/><stop offset="1" stop-color="#5B21B6" stop-opacity=".6"/>
</radialGradient>
<radialGradient id="floor"><stop offset="0" stop-color="#1D4ED8" stop-opacity=".3"/><stop offset="1" stop-color="#1D4ED8" stop-opacity="0"/></radialGradient>
<clipPath id="cortex"><path id="c" d="M30 112C14 98 18 70 38 60C42 38 66 24 88 30C104 12 140 12 156 27C180 22 205 39 207 61C226 72 230 103 214 119C214 139 194 154 172 148C158 160 136 158 125 148C108 163 78 162 68 145C49 148 31 134 30 112Z"/></clipPath>
</defs>
<ellipse cx="120" cy="196" rx="76" ry="11" fill="url(#floor)"/>
<path d="M128 138C142 150 145 170 151 187Q141 195 131 190C128 174 118 164 111 148Z" fill="#A78BFA"/>
<ellipse cx="173" cy="150" rx="34" ry="21" fill="#A855F7"/>
<g fill="none" stroke="#F5D0FE" stroke-width="2.5" stroke-linecap="round">
<path d="M144 148Q172 134 203 147"/><path d="M143 156Q173 145 202 157"/><path d="M151 164Q174 156 195 164"/></g>
<use href="#c" fill="url(#body)"/>
<g clip-path="url(#cortex)" fill="none" stroke-linecap="round" stroke-linejoin="round">
<g stroke="#7E22CE" stroke-width="7" opacity="0.55" transform="translate(1.2 2.2)"><path d="M24 98C38 88 36 74 52 74S68 84 62 94S44 100 48 112"/><path d="M48 56C60 50 74 54 74 64S88 78 98 68"/><path d="M70 36C82 42 96 34 100 46S92 60 104 66S122 60 120 48"/><path d="M112 20C108 34 124 34 134 32S150 40 142 50S138 68 152 68"/><path d="M164 28C158 40 166 50 178 46S198 50 192 62S172 66 172 78"/><path d="M218 78C204 74 194 80 196 90S214 98 206 110S188 108 184 120"/><path d="M62 94C76 100 80 86 94 90S106 106 122 100S130 80 146 86S160 104 176 94"/><path d="M30 122C44 118 50 130 64 124S78 108 92 114S100 132 116 126"/><path d="M122 100C118 112 134 118 146 112S166 108 168 120S154 134 164 146"/><path d="M52 140C64 132 78 148 90 138S108 144 106 156"/><path d="M116 126C128 130 136 124 140 136S132 150 138 156"/><path d="M184 120C192 130 204 126 214 134"/><path d="M120 76C128 70 126 62 134 64"/></g>
<g stroke="#FBCFE8" stroke-width="2.6" opacity="0.85" transform="translate(-1.2 -1.8)"><path d="M24 98C38 88 36 74 52 74S68 84 62 94S44 100 48 112"/><path d="M48 56C60 50 74 54 74 64S88 78 98 68"/><path d="M70 36C82 42 96 34 100 46S92 60 104 66S122 60 120 48"/><path d="M112 20C108 34 124 34 134 32S150 40 142 50S138 68 152 68"/><path d="M164 28C158 40 166 50 178 46S198 50 192 62S172 66 172 78"/><path d="M218 78C204 74 194 80 196 90S214 98 206 110S188 108 184 120"/><path d="M62 94C76 100 80 86 94 90S106 106 122 100S130 80 146 86S160 104 176 94"/><path d="M30 122C44 118 50 130 64 124S78 108 92 114S100 132 116 126"/><path d="M122 100C118 112 134 118 146 112S166 108 168 120S154 134 164 146"/><path d="M52 140C64 132 78 148 90 138S108 144 106 156"/><path d="M116 126C128 130 136 124 140 136S132 150 138 156"/><path d="M184 120C192 130 204 126 214 134"/><path d="M120 76C128 70 126 62 134 64"/></g>
<use href="#c" fill="url(#shade)" stroke="none"/>
<ellipse cx="82" cy="52" rx="34" ry="15" transform="rotate(-24 82 52)" fill="#FFFFFF" opacity=".28"/>
</g>
</svg>"""


# ---------------------------------------------------------
# Table Styling
# ---------------------------------------------------------
def html_table(df: pd.DataFrame, highlight_first: bool = False) -> str:
    """Build a table that matches the app palette."""
    decimals = {"Test Loss", "Macro F1", "Precision", "Recall", "F1-Score"}
    head = "".join(f"<th>{col}</th>" for col in df.columns)
    rows = ""
    for i, record in enumerate(df.to_dict("records")):
        cells = "".join(
            f"<td>{value:.4f}</td>" if col in decimals else f"<td>{value}</td>"
            for col, value in record.items()
        )
        css_class = ' class="best"' if highlight_first and i == 0 else ""
        rows += f"<tr{css_class}>{cells}</tr>"
    return (
        '<div class="bc-table"><table>'
        f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody>"
        "</table></div>"
    )


# ---------------------------------------------------------
# Clean & Balanced Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #FAF5FF 0%, #FFFFFF 55%, #FAF5FF 100%);
        color: #3B0764;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    /* Clean Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #F5EBFF !important;
        border-right: 1px solid #E9D5FF !important;
    }

    /* Wide Hero Header */
    .bc-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        background: linear-gradient(120deg, #F3E8FF 0%, #FAF5FF 50%, #FCE7F3 100%);
        border: 1px solid #E9D5FF;
        border-radius: 22px;
        padding: 28px 34px;
        margin-bottom: 22px;
        box-shadow: 0 14px 30px rgba(124, 58, 237, 0.14);
    }

    .bc-tag {
        display: inline-block;
        background: #FCE7F3;
        color: #6B21A8;
        border: 1px solid #F9A8D4;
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
        color: #3B0764;
        line-height: 1.15;
    }

    .bc-hero h1 span {
        color: #6D28D9;
    }

    .bc-hero p {
        margin: 8px 0 0;
        color: #4C1D95;
        font-size: 0.96rem;
        max-width: 680px;
        line-height: 1.55;
    }

    /* 3D brain illustration */
    .brain-svg-wrap {
        flex-shrink: 0;
        width: 200px;
        height: 185px;
        border-radius: 28px;
        background: radial-gradient(circle at 50% 40%, #FFFFFF 0%, #F3E8FF 100%);
        border: 1px solid #DDD6FE;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 12px 28px rgba(124, 58, 237, 0.18);
    }

    .brain-svg-wrap img { animation: bc-float 4s ease-in-out infinite; }

    @keyframes bc-float {
        50% { transform: translateY(-6px); }
    }

    /* Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E9D5FF !important;
        border-radius: 18px !important;
    }

    .res-box {
        background: #FAF5FF;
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
        color: #3B0764;
    }

    .res-conf {
        margin-top: 4px;
        font-size: 1rem;
        font-weight: 700;
        color: #6D28D9;
    }

    .res-desc {
        color: #4C1D95;
        font-size: 0.88rem;
        line-height: 1.55;
        margin-bottom: 14px;
    }

    .tag-ok {
        background: rgba(34, 197, 94, 0.16);
        color: #15803D;
        border: 1px solid rgba(74, 222, 128, 0.35);
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }

    .tag-warn {
        background: rgba(248, 113, 113, 0.16);
        color: #DC2626;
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
        color: #3B0764;
        margin-bottom: 4px;
    }

    .p-track {
        width: 100%;
        height: 8px;
        background: #F3E8FF;
        border-radius: 999px;
        overflow: hidden;
    }

    .p-fill {
        height: 100%;
        background: linear-gradient(90deg, #7C3AED, #EC4899);
        border-radius: 999px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-radius: 16px;
        padding: 14px 18px;
    }

    div[data-testid="stMetric"] label {
        color: #6D28D9 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #3B0764 !important;
        font-weight: 800 !important;
    }

    /* Streamlit built-in widgets */
    header[data-testid="stHeader"] { background: transparent !important; }
    h1, h2, h3, h4, p, li, label, [data-testid="stSidebar"] strong { color: #3B0764; }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    [data-testid="stImageCaption"] { color: #6D28D9 !important; opacity: 1 !important; }
    hr { border-color: #E9D5FF !important; }
    [data-testid="stFileUploaderDropzone"] {
        background: #FAF5FF !important;
        border: 2px dashed #A855F7 !important;
    }
    [data-testid="stFileUploader"] * { color: #4C1D95 !important; }
    [data-testid="stFileUploader"] button {
        background: #FFFFFF !important;
        border-color: #A855F7 !important;
    }
    button[data-baseweb="tab"] p { color: #6D28D9; font-weight: 700; }
    div[data-baseweb="tab-border"] { background: #E9D5FF !important; }

    /* Force light colours even if Streamlit is in dark mode */
    :root, .stApp { color-scheme: light; }
    [data-testid="stSidebar"] h3, [data-testid="stHeader"] *, [data-testid="stHeading"] * {
        color: #3B0764 !important;
    }
    .st-key-card_upload, .st-key-card_result {
        background: #FFFFFF !important;
        border: 1px solid #E9D5FF !important;
        border-radius: 18px !important;
    }
    .bc-info {
        background: #FAF5FF;
        border: 1px solid #E9D5FF;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
        color: #4C1D95;
    }

    .bc-note {
        text-align: center;
        color: #6D28D9;
        font-size: 0.82rem;
        margin-top: 22px;
        padding: 12px;
        border-radius: 12px;
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
    }

    @media (max-width: 820px) {
        .bc-hero {
            flex-direction: column;
            text-align: center;
        }
    }

    /* Table */
    .bc-table {
        overflow-x: auto;
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-radius: 16px;
        box-shadow: 0 10px 24px rgba(124, 58, 237, 0.10);
    }
    .bc-table table { width: 100%; margin: 0; border-collapse: collapse; border: none; }
    .bc-table th, .bc-table td {
        border: none !important;
        padding: 14px 16px;
        text-align: center;
        white-space: nowrap;
    }
    .bc-table th {
        background: #6D28D9;
        color: #FFFFFF;
        font-size: 0.9rem;
        font-weight: 700;
    }
    .bc-table td {
        color: #3B0764;
        font-size: 0.92rem;
        font-weight: 500;
        border-top: 1px solid #E9D5FF !important;
    }
    .bc-table tbody tr { border: none; background: #FFFFFF; }
    .bc-table tbody tr:nth-child(even) { background: #FAF5FF; }
    .bc-table tbody tr.best { background: #FCE7F3; }
    .bc-table tbody tr.best td { font-weight: 800; }
    .bc-table td:first-child, .bc-table th:first-child { text-align: left; }

    /* Readability */
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    [data-testid="stImageCaption"] { color: #4C1D95 !important; font-size: 0.9rem !important; }
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] label p { color: #4C1D95 !important; }
    .bc-note { color: #4C1D95; font-size: 0.9rem; }
    button[data-baseweb="tab"] p, button[role="tab"] p { color: #4C1D95; font-size: 0.95rem; }
    button[role="tab"][aria-selected="true"] p { color: #7C3AED !important; }
    div[data-baseweb="tab-highlight"] { background: #7C3AED !important; }

    /* ===== Purple gradient theme (delete this block to return to light) ===== */
    :root, .stApp { color-scheme: dark; }
    .stApp {
        background: linear-gradient(135deg, #3B0764 0%, #6B21A8 50%, #9D174D 100%) fixed;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #4C1D95 0%, #6B21A8 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.22) !important;
    }
    h1, h2, h3, h4, p, li, label, strong,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] strong,
    [data-testid="stHeader"] *, [data-testid="stHeading"] *,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    [data-testid="stImageCaption"],
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] label p,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    .bc-hero h1, .bc-hero p, .res-title, .res-desc, .p-head, .bc-note {
        color: #FFFFFF !important;
    }
    .bc-hero h1 span, .res-conf { color: #F9A8D4 !important; }
    .bc-hero, .st-key-card_upload, .st-key-card_result, div[data-testid="stMetric"],
    .bc-note, .bc-info, .res-box, .bc-table, [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.11) !important;
        border-color: rgba(255, 255, 255, 0.28) !important;
        box-shadow: 0 12px 28px rgba(76, 29, 149, 0.35);
    }
    .bc-info, [data-testid="stFileUploader"] * { color: #FFFFFF !important; }
    [data-testid="stFileUploader"] button {
        background: #7E22CE !important;
        border-color: #E9D5FF !important;
    }
    .bc-tag { background: #FCE7F3; color: #6B21A8 !important; }
    .p-track { background: rgba(255, 255, 255, 0.22); }
    .p-fill { background: linear-gradient(90deg, #E9D5FF, #F472B6); }
    .bc-table th { background: rgba(255, 255, 255, 0.20); }
    .bc-table td { color: #FFFFFF; border-top-color: rgba(255, 255, 255, 0.20) !important; }
    .bc-table tbody tr, .bc-table tbody tr:nth-child(even) { background: transparent; }
    .bc-table tbody tr.best { background: #FCE7F3; }
    .bc-table tbody tr.best td { color: #4C1D95; }
    button[data-baseweb="tab"] p, button[role="tab"] p { color: #E9D5FF !important; }
    button[role="tab"][aria-selected="true"] p { color: #FFFFFF !important; }
    div[data-baseweb="tab-highlight"] { background: #F9A8D4 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar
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
    st.caption(
        "For educational and research demonstration only. "
        "Not a substitute for medical diagnosis."
    )


# ---------------------------------------------------------
# Hero Header with improved brain SVG
# ---------------------------------------------------------
st.markdown(
    """
<div class="bc-hero">
<div>
<div class="bc-tag">RESNET50 • BRAIN MRI CLASSIFIER</div>
<h1>BrainCare <span>AI</span></h1>
<p>
Upload a brain MRI scan to classify <strong>Glioma</strong>,
<strong>Meningioma</strong>, <strong>Pituitary Tumor</strong>,
or <strong>No Tumor</strong> with class probability scores.
</p>
</div>
<div class="brain-svg-wrap" aria-hidden="true">
<img src="data:image/svg+xml;base64,__BRAIN__" width="178" alt="">
</div>
</div>
    """.replace("__BRAIN__", base64.b64encode(BRAIN_SVG.encode()).decode()),
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
def _is_valid_keras_file(path: str) -> bool:
    return (
        os.path.exists(path)
        and os.path.getsize(path) > 0
        and zipfile.is_zipfile(path)
    )


@st.cache_resource(show_spinner="Downloading & loading the model (first run only)...")
def load_model():
    if not _is_valid_keras_file(MODEL_LOCAL_PATH):
        if os.path.exists(MODEL_LOCAL_PATH):
            os.remove(MODEL_LOCAL_PATH)

        gdown.download(
            id=MODEL_FILE_ID,
            output=MODEL_LOCAL_PATH,
            quiet=False,
        )

    if not _is_valid_keras_file(MODEL_LOCAL_PATH):
        raise RuntimeError(
            "Could not download a valid model file from Google Drive. "
            "Make sure sharing is set to 'Anyone with the link'."
        )

    return tf.keras.models.load_model(
        MODEL_LOCAL_PATH,
        compile=False,
    )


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
    image = (
        ImageOps.exif_transpose(image)
        .convert("RGB")
        .resize(IMG_SIZE, Image.Resampling.BILINEAR)
    )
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
    with st.container(border=True, key="card_upload"):
        st.subheader("Upload MRI Scan")

        uploaded = st.file_uploader(
            "Choose MRI image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        if uploaded:
            img = Image.open(uploaded)
            img = ImageOps.exif_transpose(img).convert("RGB")

            st.image(
                img,
                caption=f"{uploaded.name} • {img.size[0]} × {img.size[1]} px",
                use_container_width=True,
            )
        else:
            st.caption("JPG • JPEG • PNG")


with right:
    with st.container(border=True, key="card_result"):
        st.subheader("Analysis Result")

        if not uploaded:
            st.markdown(
                '<div class="bc-info">Upload a brain MRI image on the left '
                "to see the classification here.</div>",
                unsafe_allow_html=True,
            )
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
                    <div class="res-conf">
                        Confidence: {probs[idx] * 100:.2f}%
                    </div>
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
                            <div class="p-fill"
                                 style="width:{min(pct, 100.0):.2f}%;">
                            </div>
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

tab1, tab2 = st.tabs([
    "🏆 Model Benchmark",
    "📈 ResNet50 Per-Class Metrics",
])

with tab1:
    st.caption(
        "Comparison of the evaluated architectures on the test dataset."
    )
    st.markdown(html_table(BENCHMARK, highlight_first=True), unsafe_allow_html=True)

with tab2:
    st.caption(
        "Per-class precision, recall, F1-score, and support."
    )
    st.markdown(html_table(METRICS), unsafe_allow_html=True)


# ---------------------------------------------------------
# Medical Disclaimer
# ---------------------------------------------------------
st.markdown(
    """
    <div class="bc-note">
        <strong>Medical Disclaimer:</strong>
        This application is for educational and research demonstration only.
        It is not a substitute for professional medical diagnosis,
        clinical evaluation, or medical advice.
    </div>
    """,
    unsafe_allow_html=True,
)
