
import os
import zipfile
import io

import gdown
import numpy as np
import pandas as pd
import streamlit as st

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BrainCare AI | MRI Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_LOCAL_PATH = "ResNet50_best.keras"

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

CLASS_INFO = {
    "glioma": (
        "Glioma Tumor",
        "Tumor Detected",
        "A tumor that occurs in the brain and spinal cord, originating from glial cells."
    ),
    "meningioma": (
        "Meningioma Tumor",
        "Tumor Detected",
        "A typically slow-growing tumor arising from the meninges, the membranes surrounding the brain and spinal cord."
    ),
    "notumor": (
        "No Tumor Detected",
        "Normal Scan",
        "No distinct brain tumor pattern detected in the MRI scan."
    ),
    "pituitary": (
        "Pituitary Tumor",
        "Tumor Detected",
        "Abnormal growth in the pituitary gland, often affecting hormone regulation."
    )
}

BENCHMARK = pd.DataFrame([
    {"Model": "ResNet50", "Test Accuracy": "95.90%", "Test Loss": 0.3566, "Macro F1": 0.9579, "Parameters": "24.1M"},
    {"Model": "EfficientNetB0", "Test Accuracy": "95.33%", "Test Loss": 0.3429, "Macro F1": 0.9520, "Parameters": "~5.3M"},
    {"Model": "DenseNet121", "Test Accuracy": "94.89%", "Test Loss": 0.4011, "Macro F1": 0.9479, "Parameters": "~8.0M"},
    {"Model": "Custom CNN", "Test Accuracy": "81.44%", "Test Loss": 0.7775, "Macro F1": 0.8051, "Parameters": "4.28M"}
])

METRICS = pd.DataFrame([
    {"Class": "Glioma", "Precision": 0.9970, "Recall": 0.8575, "F1-Score": 0.9220, "Support": 386},
    {"Class": "Meningioma", "Precision": 0.9282, "Recall": 0.9749, "F1-Score": 0.9510, "Support": 398},
    {"Class": "No Tumor", "Precision": 0.9412, "Recall": 1.0000, "F1-Score": 0.9697, "Support": 400},
    {"Class": "Pituitary", "Precision": 0.9780, "Recall": 1.0000, "F1-Score": 0.9889, "Support": 400}
])


# =========================================================
# CUSTOM CSS
# =========================================================


st.markdown("""
<style>

/* =========================================
   1. GLOBAL THEME
========================================= */

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #17365D;
    --blue: #3978D5;
    --blue-light: #EAF2FF;
    --background: #F4F7FC;
    --white: #FFFFFF;
    --text: #25364B;
    --muted: #8291A5;
    --border: #E5EBF3;
    --green: #219568;
    --red: #D95757;
}

html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Poppins', sans-serif !important;
}

.stApp {
    background: var(--background) !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1450px !important;
    padding: 2rem 3rem 3rem !important;
}

/* Force light appearance */

html {
    color-scheme: light !important;
}

/* =========================================
   2. SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] > div:first-child {
    background: #FFFFFF !important;
}

[data-testid="stSidebar"] * {
    font-family: 'Poppins', sans-serif !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--text);
}

[data-testid="stSidebar"] label {
    color: var(--text) !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}

.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 5px 28px;
}

.logo-icon {
    width: 48px;
    height: 48px;
    border-radius: 15px;
    background: linear-gradient(135deg, #3978D5, #79A9EF);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
}

.logo-title {
    color: var(--primary) !important;
    font-size: 20px;
    font-weight: 800;
}

.logo-title span {
    color: var(--blue);
}

.logo-subtitle {
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 1.8px;
    margin-top: 3px;
}

.sidebar-label {
    color: #9AA8BA !important;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin: 22px 0 10px 5px;
}

.sidebar-info {
    background: #F0F5FC;
    border: 1px solid #E4ECF8;
    border-radius: 14px;
    padding: 16px;
    margin-top: 25px;
    font-size: 11px;
    color: #63748B !important;
    line-height: 1.9;
}

/* Sidebar radio navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #FFFFFF;
    border-radius: 10px;
    padding: 9px 12px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #F0F5FC;
}

/* =========================================
   3. PAGE HEADER
========================================= */

.top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 30px;
}

.page-title {
    font-size: 30px !important;
    font-weight: 800 !important;
    color: var(--primary) !important;
    letter-spacing: -0.8px;
    margin: 0;
}

.page-description {
    color: var(--muted) !important;
    font-size: 12px;
    margin-top: 7px;
}

.system-status {
    background: #E6F6ED;
    color: #218354 !important;
    padding: 9px 15px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 700;
    white-space: nowrap;
}

/* =========================================
   4. CARDS
========================================= */

.card {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 18px !important;
    padding: 23px;
    margin-bottom: 18px;
    box-shadow: 0 4px 18px rgba(25, 55, 90, 0.035);
}

.card-title {
    font-size: 16px;
    color: var(--primary) !important;
    font-weight: 700;
    margin-bottom: 6px;
}

.card-subtitle {
    color: var(--muted) !important;
    font-size: 11px;
    margin-bottom: 20px;
}

/* =========================================
   5. UPLOAD AREA
========================================= */

.upload-hint {
    background: #F4F8FE !important;
    border: 1.5px dashed #A9C6ED !important;
    border-radius: 15px;
    padding: 30px 15px;
    text-align: center;
    margin-bottom: 12px;
}

.upload-icon {
    font-size: 36px;
    margin-bottom: 10px;
}

.upload-title {
    color: var(--primary) !important;
    font-size: 14px;
    font-weight: 700;
}

.upload-text {
    color: var(--muted) !important;
    font-size: 11px;
    margin-top: 6px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stFileUploader"] section {
    background: #F8FAFD !important;
    border: 1px dashed #C7D6EA !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] button {
    background: #3978D5 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

/* =========================================
   6. ANALYSIS RESULTS
========================================= */

.result-normal {
    background: #E8F7EF !important;
    color: #218354 !important;
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.result-tumor {
    background: #FFF0ED !important;
    color: #D95757 !important;
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.result-name {
    font-size: 23px;
    font-weight: 800;
    color: var(--primary) !important;
    margin: 17px 0 9px;
}

.result-description {
    font-size: 11px;
    color: #718096 !important;
    line-height: 1.9;
}

.confidence-box {
    background: #F0F5FD !important;
    border: 1px solid #E5EDFA;
    border-radius: 14px;
    padding: 17px;
    margin: 18px 0;
}

.confidence-label {
    color: var(--muted) !important;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1px;
}

.confidence-value {
    color: var(--blue) !important;
    font-size: 30px;
    font-weight: 800;
    margin-top: 5px;
}

/* =========================================
   7. PROBABILITY BARS
========================================= */

.probability-row {
    margin: 15px 0;
}

.probability-header {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    margin-bottom: 8px;
    color: var(--text) !important;
}

.probability-header b {
    color: var(--primary) !important;
}

.probability-track {
    height: 8px;
    background: #E9EEF5 !important;
    border-radius: 20px;
    overflow: hidden;
}

.probability-fill {
    height: 100%;
    background: linear-gradient(90deg, #3978D5, #80B3F7) !important;
    border-radius: 20px;
}

/* =========================================
   8. METRICS
========================================= */

.metric-card {
    background: #FFFFFF !important;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 3px 15px rgba(25, 55, 90, 0.025);
}

.metric-label {
    color: var(--muted) !important;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: var(--primary) !important;
    margin-top: 9px;
}

/* =========================================
   9. TABS
========================================= */

[data-testid="stTabs"] {
    margin-top: 20px;
}

[data-testid="stTabs"] button {
    color: #78899F !important;
    font-family: 'Poppins', sans-serif !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #3978D5 !important;
    border-bottom-color: #3978D5 !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background: #3978D5 !important;
}

/* =========================================
   10. DATAFRAMES
========================================= */

[data-testid="stDataFrame"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* =========================================
   11. STREAMLIT DEFAULT TEXT
========================================= */

.stMarkdown p,
.stMarkdown li {
    color: var(--text);
}

h1, h2, h3, h4 {
    color: var(--primary) !important;
    font-family: 'Poppins', sans-serif !important;
}

p, label, span, button, input {
    font-family: 'Poppins', sans-serif !important;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
}

/* =========================================
   12. BUTTONS
========================================= */

.stButton button {
    background: #3978D5 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton button:hover {
    background: #2865BD !important;
    color: #FFFFFF !important;
}

/* =========================================
   13. DISCLAIMER & FOOTER
========================================= */

.disclaimer {
    background: #FFF8E8 !important;
    border: 1px solid #F1E4C5;
    color: #856D38 !important;
    border-radius: 13px;
    padding: 16px 19px;
    font-size: 10px;
    line-height: 1.9;
    margin-top: 25px;
}

.footer {
    text-align: center;
    color: #9AA7B7 !important;
    font-size: 10px;
    padding: 25px 0 5px;
}

/* =========================================
   14. RESPONSIVE
========================================= */

@media (max-width: 768px) {

    .block-container {
        padding: 1.2rem 1rem 2rem !important;
    }

    .page-title {
        font-size: 23px !important;
    }

    .top-header {
        align-items: flex-start;
        gap: 12px;
    }

    .system-status {
        font-size: 9px;
    }

    .card {
        padding: 16px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-logo">
        <div class="logo-icon">🧠</div>
        <div>
            <div class="logo-title">BrainCare <span>AI</span></div>
            <div class="logo-subtitle">SCAN • DETECT • ANALYZE</div>
        </div>
    </div>

    <div class="sidebar-label">WORKSPACE</div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["MRI Analysis", "Model Performance", "About"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div class="sidebar-info">
        <b>🩺 AI-Powered MRI Analysis</b><br><br>
        An educational deep learning application
        for brain MRI image classification.
        <br><br>
        <b>Model:</b> ResNet50<br>
        <b>Input:</b> 224 × 224<br>
        <b>Classes:</b> 4
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================

def _is_valid_keras_file(path):
    return (
        os.path.exists(path)
        and os.path.getsize(path) > 0
        and zipfile.is_zipfile(path)
    )


@st.cache_resource(show_spinner="Loading AI model...")
def load_model():

    if not _is_valid_keras_file(MODEL_LOCAL_PATH):

        if os.path.exists(MODEL_LOCAL_PATH):
            os.remove(MODEL_LOCAL_PATH)

        gdown.download(
            id=MODEL_FILE_ID,
            output=MODEL_LOCAL_PATH,
            quiet=False
        )

    if not _is_valid_keras_file(MODEL_LOCAL_PATH):
        raise RuntimeError(
            "Could not download a valid model file from Google Drive. "
            "Check the sharing permissions."
        )

    return tf.keras.models.load_model(
        MODEL_LOCAL_PATH,
        compile=False
    )


try:
    model = load_model()

except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    arr = np.expand_dims(
        np.array(image, dtype=np.float32),
        axis=0
    )

    return preprocess_input(arr)


@st.cache_data(show_spinner=False, max_entries=20)
def predict(image_bytes):

    img = Image.open(io.BytesIO(image_bytes))

    prediction = model.predict(
        prepare_image(img),
        verbose=0
    )[0]

    return prediction


# =========================================================
# REUSABLE UI
# =========================================================

def probability_bar(name, value):

    percentage = float(value) * 100

    st.markdown(f"""
    <div class="probability-row">

        <div class="probability-header">
            <span>{name}</span>
            <b>{percentage:.2f}%</b>
        </div>

        <div class="probability-track">
            <div class="probability-fill"
                 style="width:{percentage:.2f}%">
            </div>
        </div>

    </div>
    """, unsafe_allow_html=True)


def metric_card(label, value):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

def page_header(title, description):

    st.markdown(f"""
    <div class="top-header">
        <div>
            <h1 class="page-title">{title}</h1>
            <div class="page-description">{description}</div>
        </div>

        <div class="system-status">
            ● AI SYSTEM READY
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# PAGE 1: MRI ANALYSIS
# =========================================================

if page == "MRI Analysis":

    page_header(
        "Brain MRI Analysis",
        "Upload a brain MRI scan and let AI analyze its image patterns."
    )

    st.markdown("""
    <div class="card">
        <div class="card-title">🧠 AI Classification</div>
        <div class="card-subtitle">
            ResNet50 Deep Learning Model • Four-Class Classification
        </div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:

        st.markdown("""
        <div class="card">
            <div class="card-title">Upload MRI Scan</div>
            <div class="card-subtitle">
                Select a brain MRI image for classification
            </div>
            <div class="upload-hint">
                <div class="upload-icon">📤</div>
                <div class="upload-title">Upload your MRI image</div>
                <div class="upload-text">
                    Supported formats: JPG, JPEG, PNG
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Choose MRI image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded:

            try:
                image = Image.open(
                    io.BytesIO(uploaded.getvalue())
                )
                image = ImageOps.exif_transpose(image).convert("RGB")

                st.image(
                    image,
                    caption=f"MRI Preview • {image.width} × {image.height} px",
                    width="stretch"
                )

            except Exception:
                st.error("Invalid image file.")
                uploaded = None

        else:

            st.info("Your MRI preview will appear here after uploading an image.")


    with right:

        st.markdown("""
        <div class="card">
            <div class="card-title">Analysis Results</div>
            <div class="card-subtitle">
                AI-generated classification and confidence scores
            </div>
        """, unsafe_allow_html=True)

        if uploaded:

            try:
                with st.spinner("Analyzing MRI image..."):
                    probs = predict(uploaded.getvalue())

                if len(probs) != len(CLASS_NAMES):
                    raise ValueError("Unexpected number of model output classes.")

                idx = int(np.argmax(probs))
                cls = CLASS_NAMES[idx]

                title, badge, description = CLASS_INFO[cls]

                status_class = (
                    "result-normal"
                    if cls == "notumor"
                    else "result-tumor"
                )

                status_icon = "✓" if cls == "notumor" else "!"

                st.markdown(f"""
                <div class="{status_class}">
                    {status_icon} {badge.upper()}
                </div>

                <div class="result-name">
                    {title}
                </div>

                <div class="result-description">
                    {description}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="confidence-box">
                    <div class="confidence-label">
                        MODEL CONFIDENCE
                    </div>
                    <div class="confidence-value">
                        {probs[idx] * 100:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Class Probability Distribution**")

                for i in np.argsort(probs)[::-1]:

                    probability_bar(
                        CLASS_NAMES[i].replace("_", " ").title(),
                        probs[i]
                    )

            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

        else:

            st.markdown("""
            <div style="
                background:#F5F8FC;
                border-radius:14px;
                padding:55px 15px;
                text-align:center;
                margin-top:15px;
            ">
                <div style="font-size:38px;">🔬</div>
                <div style="
                    color:#142B4A;
                    font-weight:700;
                    margin-top:12px;
                ">
                    Waiting for MRI Scan
                </div>
                <div style="
                    color:#8291A5;
                    font-size:11px;
                    margin-top:7px;
                ">
                    Upload an image to start AI classification
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# PAGE 2: MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    page_header(
        "Model Performance",
        "Evaluation results and comparison of deep learning architectures."
    )

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        metric_card("TEST ACCURACY", "95.90%")

    with c2:
        metric_card("MACRO F1-SCORE", "0.9579")

    with c3:
        metric_card("TEST LOSS", "0.3566")

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs([
        "🏆 Architecture Benchmark",
        "📊 Class-wise Performance"
    ])

    with tab1:

        st.markdown("""
        <div class="card">
            <div class="card-title">Model Comparison</div>
            <div class="card-subtitle">
                Performance comparison on the test dataset
            </div>
        """, unsafe_allow_html=True)

        st.dataframe(
            BENCHMARK,
            width="stretch",
            hide_index=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with tab2:

        st.markdown("""
        <div class="card">
            <div class="card-title">ResNet50 Classification Metrics</div>
            <div class="card-subtitle">
                Precision, Recall, F1-score and sample support
            </div>
        """, unsafe_allow_html=True)

        display_metrics = METRICS.copy()

        for col in ["Precision", "Recall", "F1-Score"]:
            display_metrics[col] = display_metrics[col].map(
                lambda x: f"{x * 100:.2f}%"
            )

        st.dataframe(
            display_metrics,
            width="stretch",
            hide_index=True
        )

        st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# PAGE 3: ABOUT
# =========================================================

elif page == "About":

    page_header(
        "About BrainCare AI",
        "Understanding the technology behind the application."
    )

    st.markdown("""
    <div class="card">
        <div class="card-title">🧠 Project Overview</div>
        <p class="result-description">
            BrainCare AI is an educational deep learning application
            designed to classify brain MRI images into four categories
            using a fine-tuned ResNet50 architecture.
        </p>
    </div>

    <div class="card">
        <div class="card-title">AI Model Architecture</div>
        <p class="result-description">
            The deployed model is based on ResNet50, a convolutional
            neural network architecture that uses residual connections
            to learn complex image representations.
        </p>
        <br>
        <b>Input Size:</b> 224 × 224 RGB<br>
        <b>Architecture:</b> ResNet50<br>
        <b>Output Classes:</b> 4<br>
        <b>Test Accuracy:</b> 95.90%
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="disclaimer">
    ⚠️ <b>Medical Disclaimer:</b>
    BrainCare AI is developed for educational and research
    demonstration purposes only. Its predictions are not a medical
    diagnosis and must not replace professional medical evaluation,
    radiological interpretation, or clinical advice.
</div>

<div class="footer">
    BrainCare AI © 2026 • Deep Learning MRI Classification • Powered by ResNet50
</div>
""", unsafe_allow_html=True)
