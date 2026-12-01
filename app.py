
import os
import io
import zipfile

import gdown
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# ENVIRONMENT
# =========================================================

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="BrainCare AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# MODEL CONFIGURATION
# =========================================================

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
    {
        "Model": "ResNet50 (Deployed)",
        "Test Accuracy": "95.90%",
        "Test Loss": 0.3566,
        "Macro F1": 0.9579,
        "Parameters": "24.1M"
    },
    {
        "Model": "EfficientNetB0",
        "Test Accuracy": "95.33%",
        "Test Loss": 0.3429,
        "Macro F1": 0.9520,
        "Parameters": "~5.3M"
    },
    {
        "Model": "DenseNet121",
        "Test Accuracy": "94.89%",
        "Test Loss": 0.4011,
        "Macro F1": 0.9479,
        "Parameters": "~8.0M"
    },
    {
        "Model": "Custom CNN",
        "Test Accuracy": "81.44%",
        "Test Loss": 0.7775,
        "Macro F1": 0.8051,
        "Parameters": "4.28M"
    }
])

METRICS = pd.DataFrame([
    {
        "Class": "Glioma",
        "Precision": 0.9970,
        "Recall": 0.8575,
        "F1-Score": 0.9220,
        "Support": 386
    },
    {
        "Class": "Meningioma",
        "Precision": 0.9282,
        "Recall": 0.9749,
        "F1-Score": 0.9510,
        "Support": 398
    },
    {
        "Class": "No Tumor",
        "Precision": 0.9412,
        "Recall": 1.0000,
        "F1-Score": 0.9697,
        "Support": 400
    },
    {
        "Class": "Pituitary",
        "Precision": 0.9780,
        "Recall": 1.0000,
        "F1-Score": 0.9889,
        "Support": 400
    }
])


# =========================================================
# PREMIUM CLINICAL DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap'
);

/* -----------------------------------------
   GLOBAL
----------------------------------------- */

:root {
    --navy: #172B45;
    --navy-light: #344B65;

    --teal: #168F91;
    --teal-dark: #117778;
    --teal-soft: #EAF6F5;

    --white: #FFFFFF;
    --surface: #F8FAFB;

    --text: #35465A;
    --muted: #8996A5;

    --border: #E9EDF1;

    --success: #23865B;
    --success-bg: #EDF7F1;

    --danger: #C85D57;
    --danger-bg: #FDF1EF;
}

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif !important;
}

.stApp {
    background: #FFFFFF !important;
    color: var(--text) !important;
}

[data-testid="stAppViewContainer"] {
    background: #FFFFFF !important;
}

[data-testid="stHeader"] {
    background: #FFFFFF !important;
}

.block-container {
    max-width: 1450px !important;
    padding: 2rem 3rem 3rem !important;
}

/* -----------------------------------------
   SIDEBAR
----------------------------------------- */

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

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 4px 30px;
}

.brand-icon {
    width: 46px;
    height: 46px;
    border-radius: 13px;
    background: var(--navy);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
}

.brand-name {
    font-size: 19px;
    font-weight: 800;
    color: var(--navy);
    letter-spacing: -0.7px;
}

.brand-name span {
    color: var(--teal);
}

.brand-tagline {
    font-size: 8px;
    color: var(--muted);
    letter-spacing: 1.7px;
    margin-top: 3px;
}

.sidebar-heading {
    color: #A0AAB5;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.7px;
    margin: 20px 0 12px;
}

/* Navigation */

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 9px;
    transition: 0.2s;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #F3F7F7;
}

[data-testid="stSidebar"] [data-testid="stRadio"] p {
    font-size: 12px;
    font-weight: 500;
    color: var(--navy);
}

.sidebar-bottom {
    margin-top: 35px;
    border-top: 1px solid var(--border);
    padding-top: 18px;
    font-size: 10px;
    color: var(--muted);
    line-height: 2;
}

.sidebar-bottom strong {
    color: var(--navy);
}

/* -----------------------------------------
   HEADER
----------------------------------------- */

.header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 30px;
    gap: 15px;
}

.header-title {
    font-size: 27px;
    font-weight: 700;
    color: var(--navy);
    letter-spacing: -0.8px;
    margin: 0;
}

.header-description {
    color: var(--muted);
    font-size: 11px;
    margin-top: 6px;
}

.header-status {
    border: 1px solid #D8EDE8;
    background: #F5FAF8;
    color: var(--success);
    border-radius: 30px;
    padding: 8px 13px;
    font-size: 9px;
    font-weight: 600;
    white-space: nowrap;
}

/* -----------------------------------------
   SECTION TITLES
----------------------------------------- */

.section-heading {
    font-size: 16px;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 5px;
}

.section-description {
    color: var(--muted);
    font-size: 10px;
    line-height: 1.8;
}

/* -----------------------------------------
   CARDS
----------------------------------------- */

.card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 22px;
    margin-bottom: 18px;
}

.card-heading {
    font-size: 14px;
    font-weight: 700;
    color: var(--navy);
}

.card-description {
    font-size: 10px;
    color: var(--muted);
    margin-top: 5px;
    margin-bottom: 20px;
}

/* -----------------------------------------
   UPLOAD
----------------------------------------- */

.upload-area {
    background: #FAFCFC;
    border: 1px dashed #B8D8D5;
    border-radius: 12px;
    padding: 26px 15px;
    text-align: center;
    margin: 16px 0;
}

.upload-icon {
    font-size: 30px;
    color: var(--teal);
    margin-bottom: 10px;
}

.upload-title {
    font-size: 13px;
    font-weight: 600;
    color: var(--navy);
}

.upload-description {
    font-size: 10px;
    color: var(--muted);
    margin-top: 7px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 10px !important;
}

[data-testid="stFileUploader"] section {
    background: #FAFCFC !important;
    border: 1px dashed #C8DAD9 !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploader"] button {
    background: var(--navy) !important;
    color: white !important;
    border: none !important;
    border-radius: 7px !important;
    font-size: 11px !important;
}

/* -----------------------------------------
   MRI PREVIEW
----------------------------------------- */

.preview-label {
    font-size: 10px;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
}

/* -----------------------------------------
   RESULT
----------------------------------------- */

.result-status {
    display: inline-flex;
    padding: 7px 12px;
    border-radius: 6px;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

.normal {
    background: var(--success-bg);
    color: var(--success);
}

.abnormal {
    background: var(--danger-bg);
    color: var(--danger);
}

.result-title {
    color: var(--navy);
    font-size: 22px;
    font-weight: 700;
    margin: 15px 0 8px;
}

.result-description {
    color: var(--muted);
    font-size: 10px;
    line-height: 1.9;
}

.confidence-panel {
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 17px;
    margin: 20px 0;
}

.confidence-label {
    color: var(--muted);
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 1px;
}

.confidence-value {
    color: var(--teal);
    font-size: 30px;
    font-weight: 700;
    margin-top: 4px;
}

/* -----------------------------------------
   PROBABILITY
----------------------------------------- */

.probability-item {
    margin: 15px 0;
}

.probability-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 7px;
    font-size: 10px;
    color: var(--text);
}

.probability-header strong {
    color: var(--navy);
}

.probability-track {
    height: 7px;
    width: 100%;
    background: #EDF1F3;
    border-radius: 20px;
    overflow: hidden;
}

.probability-fill {
    height: 100%;
    background: var(--teal);
    border-radius: 20px;
}

/* -----------------------------------------
   METRIC CARDS
----------------------------------------- */

.metric-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 19px;
    height: 100%;
}

.metric-label {
    color: var(--muted);
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 0.6px;
}

.metric-value {
    font-size: 25px;
    font-weight: 700;
    color: var(--navy);
    margin-top: 9px;
}

.metric-note {
    font-size: 9px;
    color: var(--teal);
    margin-top: 5px;
}

/* -----------------------------------------
   TABS
----------------------------------------- */

[data-testid="stTabs"] {
    margin-top: 20px;
}

[data-testid="stTabs"] button {
    font-family: 'Poppins', sans-serif !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    color: var(--muted) !important;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--teal) !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background: var(--teal) !important;
}

/* -----------------------------------------
   DATAFRAME
----------------------------------------- */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}

/* -----------------------------------------
   BUTTONS
----------------------------------------- */

.stButton button {
    background: var(--teal) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--teal) !important;
    border-radius: 8px !important;
    font-family: 'Poppins', sans-serif !important;
    font-size: 11px !important;
    font-weight: 600 !important;
}

.stButton button:hover {
    background: var(--teal-dark) !important;
    border-color: var(--teal-dark) !important;
}

/* -----------------------------------------
   ALERTS
----------------------------------------- */

[data-testid="stAlert"] {
    border-radius: 9px !important;
    font-size: 11px !important;
}

/* -----------------------------------------
   TYPOGRAPHY
----------------------------------------- */

h1, h2, h3, h4 {
    font-family: 'Poppins', sans-serif !important;
    color: var(--navy) !important;
}

p, label, span, button {
    font-family: 'Poppins', sans-serif;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
}

/* -----------------------------------------
   DISCLAIMER & FOOTER
----------------------------------------- */

.disclaimer {
    border: 1px solid #EEE7D7;
    background: #FFFCF6;
    border-radius: 10px;
    padding: 14px 17px;
    color: #857653;
    font-size: 9px;
    line-height: 1.9;
    margin-top: 25px;
}

.footer {
    text-align: center;
    color: #A1ACB8;
    font-size: 9px;
    padding: 25px 0 5px;
}

/* -----------------------------------------
   RESPONSIVE
----------------------------------------- */

@media (max-width: 768px) {

    .block-container {
        padding: 1.2rem 1rem 2rem !important;
    }

    .header-title {
        font-size: 21px;
    }

    .header {
        align-items: flex-start;
    }

    .card {
        padding: 16px;
    }

    .metric-value {
        font-size: 21px;
    }
}

</style>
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


@st.cache_resource(show_spinner="Loading BrainCare AI model...")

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
            "Check sharing permissions."
        )

    return tf.keras.models.load_model(
        MODEL_LOCAL_PATH,
        compile=False
    )


try:

    model = load_model()

except Exception as exc:

    st.error(f"Model loading failed: {exc}")

    st.info(
        "Check TensorFlow and Keras versions in requirements.txt."
    )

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


@st.cache_data(
    show_spinner=False,
    max_entries=20
)

def predict(image_bytes):

    img = Image.open(
        io.BytesIO(image_bytes)
    )

    return model.predict(
        prepare_image(img),
        verbose=0
    )[0]


# =========================================================
# REUSABLE COMPONENTS
# =========================================================

def page_header(title, description):

    st.markdown(f"""
    <div class="header">

        <div>
            <h1 class="header-title">{title}</h1>

            <div class="header-description">
                {description}
            </div>
        </div>

        <div class="header-status">
            ● SYSTEM READY
        </div>

    </div>
    """, unsafe_allow_html=True)


def section_title(title, description=""):

    st.markdown(f"""
    <div style="margin-bottom:18px">

        <div class="section-heading">
            {title}
        </div>

        <div class="section-description">
            {description}
        </div>

    </div>
    """, unsafe_allow_html=True)


def metric_card(label, value, note="Model Evaluation"):

    st.markdown(f"""
    <div class="metric-card">

        <div class="metric-label">
            {label}
        </div>

        <div class="metric-value">
            {value}
        </div>

        <div class="metric-note">
            {note}
        </div>

    </div>
    """, unsafe_allow_html=True)


def probability_bar(name, value):

    percentage = float(value) * 100

    st.markdown(f"""
    <div class="probability-item">

        <div class="probability-header">
            <span>{name}</span>
            <strong>{percentage:.2f}%</strong>
        </div>

        <div class="probability-track">

            <div class="probability-fill"
                 style="width:{percentage:.2f}%">
            </div>

        </div>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">

        <div class="brand-icon">🧠</div>

        <div>
            <div class="brand-name">
                BrainCare <span>AI</span>
            </div>

            <div class="brand-tagline">
                SCAN • DETECT • ANALYZE
            </div>
        </div>

    </div>

    <div class="sidebar-heading">
        MAIN MENU
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "MRI Analysis",
            "Model Performance",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div class="sidebar-bottom">

        <strong>BrainCare AI</strong><br>
        AI-Powered MRI Classification<br><br>

        Model: ResNet50<br>
        Input: 224 × 224 RGB<br>
        Classes: 4

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MRI ANALYSIS PAGE
# =========================================================

if page == "MRI Analysis":

    page_header(
        "Brain MRI Analysis",
        "AI-powered brain MRI image classification."
    )

    section_title(
        "Scan Analysis",
        "Upload an MRI scan to generate an AI classification result."
    )

    left, right = st.columns(
        [1, 1],
        gap="large"
    )

    # -----------------------------------------
    # LEFT: UPLOAD & PREVIEW
    # -----------------------------------------

    with left:

        st.markdown("""
        <div class="card">

            <div class="card-heading">
                Upload MRI Scan
            </div>

            <div class="card-description">
                Select an MRI image from your device.
            </div>

            <div class="upload-area">

                <div class="upload-icon">↑</div>

                <div class="upload-title">
                    Choose your MRI image
                </div>

                <div class="upload-description">
                    JPG, JPEG or PNG
                </div>

            </div>

        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Upload MRI",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded:

            try:

                image = Image.open(
                    io.BytesIO(uploaded.getvalue())
                )

                image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

                st.markdown(
                    '<div class="preview-label">MRI IMAGE PREVIEW</div>',
                    unsafe_allow_html=True
                )

                st.image(
                    image,
                    width="stretch"
                )

                st.caption(
                    f"Image dimensions: {image.width} × {image.height} px"
                )

            except Exception:

                st.error("Invalid image file.")
                uploaded = None

        else:

            st.markdown("""
            <div style="
                border:1px solid #E9EDF1;
                border-radius:11px;
                padding:35px 15px;
                text-align:center;
                color:#8996A5;
                font-size:11px;
            ">
                MRI preview will appear here after upload.
            </div>
            """, unsafe_allow_html=True)


    # -----------------------------------------
    # RIGHT: ANALYSIS RESULT
    # -----------------------------------------

    with right:

        st.markdown("""
        <div class="card">

            <div class="card-heading">
                Analysis Results
            </div>

            <div class="card-description">
                Classification output from the ResNet50 model.
            </div>

        """, unsafe_allow_html=True)

        if uploaded:

            try:

                with st.spinner("Analyzing MRI scan..."):

                    probs = predict(
                        uploaded.getvalue()
                    )

                if len(probs) != len(CLASS_NAMES):
                    raise ValueError(
                        "Unexpected number of output classes."
                    )

                idx = int(np.argmax(probs))

                cls = CLASS_NAMES[idx]

                title, badge, description = CLASS_INFO[cls]

                status_class = (
                    "normal"
                    if cls == "notumor"
                    else "abnormal"
                )

                st.markdown(f"""
                <div class="result-status {status_class}">
                    {badge.upper()}
                </div>

                <div class="result-title">
                    {title}
                </div>

                <div class="result-description">
                    {description}
                </div>

                <div class="confidence-panel">

                    <div class="confidence-label">
                        MODEL CONFIDENCE
                    </div>

                    <div class="confidence-value">
                        {probs[idx] * 100:.2f}%
                    </div>

                </div>

                <div class="card-heading">
                    Class Probability Distribution
                </div>

                <div class="card-description">
                    Prediction scores for all four classes.
                </div>

                """, unsafe_allow_html=True)

                for i in np.argsort(probs)[::-1]:

                    probability_bar(
                        CLASS_NAMES[i].replace(
                            "_", " "
                        ).title(),
                        probs[i]
                    )

            except Exception as exc:

                st.error(
                    f"Analysis failed: {exc}"
                )

        else:

            st.markdown("""
            <div style="
                text-align:center;
                padding:65px 15px;
                border:1px solid #EDF0F3;
                border-radius:10px;
                background:#FAFBFC;
                margin-top:15px;
            ">

                <div style="
                    font-size:32px;
                    margin-bottom:15px;
                ">
                    ◎
                </div>

                <div style="
                    color:#172B45;
                    font-size:13px;
                    font-weight:600;
                ">
                    Awaiting MRI Scan
                </div>

                <div style="
                    color:#8996A5;
                    font-size:10px;
                    margin-top:7px;
                ">
                    Upload an image to begin analysis.
                </div>

            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# MODEL PERFORMANCE PAGE
# =========================================================

elif page == "Model Performance":

    page_header(
        "Model Performance",
        "Evaluation and comparison of the trained deep learning models."
    )

    section_title(
        "Performance Overview",
        "ResNet50 evaluation results on the held-out test dataset."
    )

    c1, c2, c3 = st.columns(
        3,
        gap="medium"
    )

    with c1:
        metric_card(
            "TEST ACCURACY",
            "95.90%"
        )

    with c2:
        metric_card(
            "MACRO F1-SCORE",
            "0.9579"
        )

    with c3:
        metric_card(
            "TEST LOSS",
            "0.3566"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs([
        "Architecture Benchmark",
        "Class-wise Metrics"
    ])

    with tab1:

        section_title(
            "Model Architecture Comparison",
            "Comparison of all evaluated models on the test dataset."
        )

        st.dataframe(
            BENCHMARK,
            width="stretch",
            hide_index=True
        )

    with tab2:

        section_title(
            "ResNet50 Classification Metrics",
            "Detailed precision, recall, F1-score and support."
        )

        display_metrics = METRICS.copy()

        for col in [
            "Precision",
            "Recall",
            "F1-Score"
        ]:

            display_metrics[col] = display_metrics[col].map(
                lambda x: f"{x * 100:.2f}%"
            )

        st.dataframe(
            display_metrics,
            width="stretch",
            hide_index=True
        )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    page_header(
        "About BrainCare AI",
        "Project overview and technical information."
    )

    section_title(
        "Project Overview",
        "An educational AI application for brain MRI classification."
    )

    st.markdown("""
    <div class="card">

        <div class="card-heading">
            About the Project
        </div>

        <div class="result-description">
            BrainCare AI is a deep learning application that classifies
            brain MRI images into four categories using a fine-tuned
            ResNet50 architecture.
        </div>

    </div>

    <div class="card">

        <div class="card-heading">
            Model Architecture
        </div>

        <div class="result-description">

            <b>Architecture:</b> ResNet50<br><br>

            <b>Input Dimensions:</b> 224 × 224 RGB<br><br>

            <b>Output Classes:</b> 4<br><br>

            <b>Test Accuracy:</b> 95.90%<br><br>

            <b>Macro F1-Score:</b> 0.9579

        </div>

    </div>

    """, unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="disclaimer">

    <b>Medical Disclaimer</b><br>

    BrainCare AI is developed for educational and research
    demonstration purposes only. Its predictions are not a medical
    diagnosis and must not replace professional medical evaluation,
    radiological interpretation, or clinical advice.

</div>

<div class="footer">

    BrainCare AI © 2026<br>
    Deep Learning MRI Classification • Powered by ResNet50

</div>
""", unsafe_allow_html=True)
