
import os
import html
import gdown
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BrainCare AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 2. CONSTANTS & MODEL CONFIGURATION
# =========================================================
MODEL_FILE_ID = "1YGD7e-MkYiSZbwtVMMOTzIXa4FyZqcrq"
MODEL_URL = f"https://drive.google.com/uc?id={MODEL_FILE_ID}"
MODEL_LOCAL_PATH = "ResNet50_best.keras"

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

CLASS_INFO = {
    "glioma": {
        "title": "Glioma Tumor",
        "badge": "🟠 Tumor Detected",
        "description": (
            "A type of tumor that occurs in the brain and spinal cord, "
            "originating from glial cells."
        ),
        "test_f1": "0.9220",
        "test_precision": "0.9970",
        "test_recall": "0.8575",
        "icon": "🧠",
    },

    "meningioma": {
        "title": "Meningioma Tumor",
        "badge": "🟡 Tumor Detected",
        "description": (
            "A typically slow-growing tumor arising from the meninges, "
            "the membranes that surround the brain and spinal cord."
        ),
        "test_f1": "0.9510",
        "test_precision": "0.9282",
        "test_recall": "0.9749",
        "icon": "🔬",
    },

    "notumor": {
        "title": "No Tumor (Normal)",
        "badge": "🟢 Normal Scan",
        "description": (
            "No distinct brain tumor pattern detected in the MRI scan."
        ),
        "test_f1": "0.9697",
        "test_precision": "0.9412",
        "test_recall": "1.0000",
        "icon": "🛡️",
    },

    "pituitary": {
        "title": "Pituitary Tumor",
        "badge": "🔵 Tumor Detected",
        "description": (
            "Abnormal growths that develop in the pituitary gland, "
            "often affecting hormone regulation."
        ),
        "test_f1": "0.9889",
        "test_precision": "0.9780",
        "test_recall": "1.0000",
        "icon": "🧠",
    },
}


BENCHMARK_SUMMARY = [
    {
        "Model": "ResNet50 (Deployed)",
        "Test Accuracy": "95.90%",
        "Test Loss": "0.3566",
        "Macro F1": "0.9579",
        "Total Params": "24,114,308",
    },
    {
        "Model": "EfficientNetB0",
        "Test Accuracy": "95.33%",
        "Test Loss": "0.3429",
        "Macro F1": "0.9520",
        "Total Params": "~5.3M",
    },
    {
        "Model": "DenseNet121",
        "Test Accuracy": "94.89%",
        "Test Loss": "0.4011",
        "Macro F1": "0.9479",
        "Total Params": "~8.0M",
    },
    {
        "Model": "Custom CNN (Scratch)",
        "Test Accuracy": "81.44%",
        "Test Loss": "0.7775",
        "Macro F1": "0.8051",
        "Total Params": "4,276,740",
    },
]


METRICS_DATA = [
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
]


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* -------------------------
   Global
------------------------- */

:root {
    --navy: #15366d;
    --blue: #3275d8;
    --blue2: #50a9ed;
    --sky: #e0edff;
    --mist: #f5f8ff;
    --text: #1b345f;
    --muted: #617492;
    --line: #b6d0e9;
}

* {
    font-family: 'Poppins', sans-serif;
}

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(
        180deg,
        #edf4ff 0%,
        #e8f1ff 65%,
        #dceaff 100%
    );
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding: 0 2.2rem 2rem;
}

/* -------------------------
   Header
------------------------- */

.hero {
    position: relative;
    width: calc(100% + 4.4rem);
    margin-left: -2.2rem;
    margin-right: -2.2rem;
    margin-top: -1rem;
    margin-bottom: 24px;
    min-height: 185px;

    padding: 25px 5%;

    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;

    overflow: hidden;

    background: linear-gradient(
        105deg,
        #edf3ff 0%,
        #dceaff 48%,
        #a9cdf5 100%
    );

    border-bottom: 1px solid rgba(169,200,245,.6);
}

.hero::before {
    content: "";
    position: absolute;
    width: 65%;
    height: 180px;
    left: -5%;
    bottom: -105px;

    border-radius: 50%;
    background: rgba(255,255,255,.45);
    transform: rotate(-8deg);
}

.hero::after {
    content: "";
    position: absolute;
    width: 55%;
    height: 150px;
    right: -10%;
    bottom: -95px;

    border-radius: 50%;
    background: rgba(115,171,239,.23);
}

.brand {
    display: flex;
    align-items: center;
    gap: 18px;
    position: relative;
    z-index: 2;
}

.brand-icon {
    width: 105px;
    height: 105px;

    display: flex;
    align-items: center;
    justify-content: center;

    font-size: 76px;
    filter: drop-shadow(0 7px 9px rgba(47,111,224,.2));
}

.brand-title {
    color: var(--navy);
    font-size: clamp(2.2rem, 4vw, 3.2rem);
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -1px;
    margin: 0;
}

.brand-title span {
    color: var(--blue);
}

.brand-subtitle {
    margin-top: 7px;
    font-size: 1rem;
    color: #26406f;
    letter-spacing: .12em;
    font-weight: 500;
}

.hero-right {
    position: relative;
    z-index: 2;

    display: flex;
    align-items: center;
    gap: 24px;
}

.tagline {
    font-size: 1.25rem;
    font-style: italic;
    color: #24427a;
    white-space: nowrap;
}

.tagline span {
    color: var(--blue);
}

.brain-art {
    font-size: 100px;
    filter: drop-shadow(0 10px 15px rgba(47,111,224,.2));
}

/* -------------------------
   Intro
------------------------- */

.intro {
    color: var(--muted);
    font-size: .98rem;
    line-height: 1.8;
    margin: 0 0 20px;
}

.intro strong {
    color: var(--navy);
}

/* -------------------------
   Main Cards
------------------------- */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(250,252,255,.88);
    border: 1px solid rgba(255,255,255,.95);
    border-radius: 34px;

    padding: 20px;

    box-shadow:
        0 2px 0 rgba(255,255,255,.95) inset,
        0 15px 45px -25px rgba(47,111,224,.28),
        0 4px 16px rgba(47,111,224,.05);
}

/* -------------------------
   Section Titles
------------------------- */

.section-title {
    color: var(--navy);
    font-size: 1.25rem;
    font-weight: 600;

    display: inline-flex;
    align-items: center;
    gap: 11px;

    background: #e3edfd;
    padding: 10px 24px;
    border-radius: 50px;

    margin-bottom: 16px;
}

.section-title span {
    font-size: 1.4rem;
}

/* -------------------------
   Upload Card
------------------------- */

.upload-heading {
    color: var(--navy);
    font-size: 1.8rem;
    font-weight: 600;
    text-align: center;
    margin: 0;
}

.upload-description {
    text-align: center;
    color: var(--muted);
    font-size: 1rem;
    line-height: 1.7;
    max-width: 340px;
    margin: 8px auto 18px;
}

.upload-art {
    min-height: 175px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 5px;
}

.upload-brain {
    font-size: 105px;
    filter: drop-shadow(0 8px 12px rgba(47,111,224,.2));
}

.upload-icon {
    font-size: 30px;
    background: linear-gradient(135deg,#3478df,#4aa8ed);
    width: 55px;
    height: 55px;
    border-radius: 50%;

    display: flex;
    align-items: center;
    justify-content: center;

    margin-top: -38px;
    margin-left: 85px;
    border: 3px solid #edf5ff;
}

/* File uploader */
[data-testid="stFileUploader"] {
    width: 100%;
}

[data-testid="stFileUploader"] section {
    background: rgba(237,245,255,.65);
    border: 2px dashed #b6cfe3;
    border-radius: 25px;
    padding: 22px 15px;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--blue);
    background: #eaf3ff;
}

[data-testid="stFileUploader"] button {
    background: linear-gradient(100deg,#2d65d2,#4ca9e9);
    color: white;
    border: none;
    border-radius: 50px;
    font-weight: 600;
}

[data-testid="stFileUploader"] small {
    color: var(--muted);
}

/* Uploaded image */
[data-testid="stImage"] img {
    border-radius: 20px;
    box-shadow: 0 12px 25px -12px rgba(20,52,107,.3);
}

/* -------------------------
   Result
------------------------- */

.result-placeholder {
    min-height: 280px;

    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;

    text-align: center;
    color: var(--muted);
    gap: 10px;
}

.placeholder-icon {
    font-size: 90px;
    filter: drop-shadow(0 8px 12px rgba(47,111,224,.2));
}

.result-heading {
    color: var(--navy);
    font-size: 2rem;
    font-weight: 700;
    margin: 0;
}

.result-badge {
    display: inline-flex;
    align-items: center;
    gap: 12px;

    background: #e0ebfc;
    padding: 13px 18px;
    border-radius: 20px;

    color: var(--navy);
    font-size: 1.1rem;
    font-weight: 600;

    width: 100%;
}

.result-icon {
    width: 60px;
    height: 60px;
    min-width: 60px;

    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;

    background: linear-gradient(145deg,#4b9bf0,#1e62d0);
    color: white;
    font-size: 31px;

    box-shadow: 0 8px 14px -6px rgba(29,78,216,.5);
}

.result-confidence {
    margin: 15px 0 8px;
    font-size: 1.1rem;
    color: var(--text);
}

.result-confidence strong {
    font-size: 2.5rem;
    color: var(--blue);
    font-weight: 700;
}

.result-description {
    font-size: .98rem;
    color: #253d67;
    line-height: 1.8;
    margin-top: 12px;
}

.result-status {
    display: inline-block;
    padding: 7px 14px;
    border-radius: 50px;
    background: #e5efff;
    color: #275da9;
    font-size: .88rem;
    font-weight: 600;
    margin-bottom: 10px;
}

/* -------------------------
   Probability Tray
------------------------- */

.probability-tray {
    background: #e1edfd;
    border-radius: 24px;
    padding: 20px 22px;
    margin-top: 18px;
}

.tray-title {
    color: var(--navy);
    font-weight: 600;
    font-size: 1.05rem;
    margin-bottom: 16px;
}

.prob-row {
    margin-bottom: 13px;
}

.prob-label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #536b91;
    font-size: .88rem;
    margin-bottom: 6px;
}

.prob-label.best {
    color: var(--navy);
    font-weight: 700;
}

.prob-track {
    height: 9px;
    width: 100%;
    background: #f6f9ff;
    border-radius: 50px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    border-radius: 50px;
    background: #91baf2;
}

.prob-fill.best {
    background: linear-gradient(90deg,#2d5fd4,#4aa8f2);
}

/* -------------------------
   Metrics Cards
------------------------- */

.metric-box {
    background: #e7f0ff;
    border-radius: 20px;
    padding: 17px 12px;
    text-align: center;
    height: 100%;
}

.metric-label {
    font-size: .85rem;
    color: var(--muted);
    font-weight: 500;
}

.metric-value {
    font-size: 1.7rem;
    color: var(--blue);
    font-weight: 700;
    margin-top: 5px;
}

/* -------------------------
   Benchmark
------------------------- */

.benchmark-title {
    color: var(--navy);
    font-size: 1.55rem;
    font-weight: 700;
    margin: 12px 0 18px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    background: #e3edfd;
    color: var(--navy);
    border-radius: 50px;
    padding: 10px 22px;
    font-weight: 600;
    border: none;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(100deg,#2d65d2,#4ca9e9);
    color: white !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

.stDataFrame {
    border-radius: 15px;
    overflow: hidden;
}

/* -------------------------
   Disclaimer & Footer
------------------------- */

.disclaimer {
    background: #fff6df;
    color: #82611e;
    border-radius: 16px;
    padding: 13px 18px;
    font-size: .88rem;
    line-height: 1.7;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: var(--muted);
    font-size: .85rem;
    padding: 25px 0 5px;
}

/* -------------------------
   Alerts
------------------------- */

[data-testid="stAlert"] {
    border-radius: 16px;
}

/* -------------------------
   Responsive
------------------------- */

@media(max-width: 900px) {

    .hero {
        min-height: 140px;
        padding: 20px 4%;
    }

    .brand-icon {
        font-size: 60px;
        width: 70px;
        height: 70px;
    }

    .brand-title {
        font-size: 2rem;
    }

    .tagline {
        display: none;
    }

    .brain-art {
        font-size: 65px;
    }

    .block-container {
        padding-left: 1.2rem;
        padding-right: 1.2rem;
    }

    .hero {
        width: calc(100% + 2.4rem);
        margin-left: -1.2rem;
        margin-right: -1.2rem;
    }
}

@media(max-width: 600px) {

    .hero {
        min-height: 120px;
    }

    .brand {
        gap: 8px;
    }

    .brand-icon {
        width: 50px;
        height: 60px;
        font-size: 45px;
    }

    .brand-title {
        font-size: 1.6rem;
    }

    .brand-subtitle {
        font-size: .7rem;
    }

    .brain-art {
        font-size: 45px;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        padding: 13px;
        border-radius: 25px;
    }

    .upload-heading {
        font-size: 1.4rem;
    }

    .result-confidence strong {
        font-size: 1.9rem;
    }

    .metric-value {
        font-size: 1.3rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Downloading & loading fine-tuned ResNet50...")
def load_resnet_model() -> tf.keras.Model:

    if not os.path.exists(MODEL_LOCAL_PATH):

        gdown.download(
            MODEL_URL,
            MODEL_LOCAL_PATH,
            quiet=False
        )

    if (
        not os.path.exists(MODEL_LOCAL_PATH)
        or os.path.getsize(MODEL_LOCAL_PATH) == 0
    ):
        raise RuntimeError(
            "Failed to download the model from Google Drive. "
            "Check that sharing is set to Anyone with the link."
        )

    model = tf.keras.models.load_model(
        MODEL_LOCAL_PATH,
        compile=False
    )

    return model


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def prepare_image(image: Image.Image) -> np.ndarray:

    rgb_image = image.convert("RGB").resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    img_array = np.array(
        rgb_image,
        dtype=np.float32
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    return preprocess_input(img_array)


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def render_probability_bars(probs):

    sorted_probs = sorted(
        zip(CLASS_NAMES, probs),
        key=lambda x: x[1],
        reverse=True
    )

    bars_html = ""

    for i, (name, probability) in enumerate(sorted_probs):

        percentage = float(probability) * 100

        safe_name = html.escape(name)

        best_class = "best" if i == 0 else ""

        bars_html += f"""
        <div class="prob-row">

            <div class="prob-label {best_class}">
                <span>{safe_name}</span>
                <span>{percentage:.2f}%</span>
            </div>

            <div class="prob-track">
                <div
                    class="prob-fill {best_class}"
                    style="width:{percentage:.2f}%">
                </div>
            </div>

        </div>
        """

    return f"""
    <div class="probability-tray">

        <div class="tray-title">
            📊 Class Probability Distribution
        </div>

        {bars_html}

    </div>
    """


def render_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 7. HEADER
# =========================================================

st.markdown("""
<div class="hero">

    <div class="brand">

        <div class="brand-icon">
            🧠
        </div>

        <div>
            <div class="brand-title">
                BrainCare <span>AI</span>
            </div>

            <div class="brand-subtitle">
                SCAN • DETECT • ANALYZE
            </div>
        </div>

    </div>

    <div class="hero-right">

        <div class="tagline">
            Advanced MRI Analysis...
            <span>Smarter Healthcare ♡</span>
        </div>

        <div class="brain-art">
            🧠
        </div>

    </div>

</div>
""", unsafe_allow_html=True)


st.markdown("""
<div class="intro">
    Upload a brain MRI scan for AI-powered classification using
    our fine-tuned <strong>ResNet50</strong> model.
    The system classifies scans into four categories:
    Glioma, Meningioma, Pituitary Tumor, and No Tumor.
</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. LOAD MODEL
# =========================================================

try:

    model = load_resnet_model()

except Exception as exc:

    st.error(f"Error loading model: {exc}")
    st.stop()


# =========================================================
# 9. UPLOAD & RESULT LAYOUT
# =========================================================

col_upload, col_result = st.columns(
    [0.96, 1.08],
    gap="small"
)


# ---------------------------------------------------------
# Upload Card
# ---------------------------------------------------------

with col_upload:

    with st.container(border=True):

        st.markdown("""
        <div class="section-title">
            <span>✦</span>
            Upload MRI Scan
        </div>

        <div class="upload-art">
            <div class="upload-brain">🧠</div>
            <div class="upload-icon">📷</div>
        </div>

        <h2 class="upload-heading">
            Upload a Brain MRI
        </h2>

        <p class="upload-description">
            Select a clear brain MRI image for AI analysis
            and tumor classification.
        </p>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose MRI Image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG",
            label_visibility="collapsed"
        )

        if uploaded_file is not None:

            pil_img = Image.open(uploaded_file)

            st.image(
                pil_img,
                caption=(
                    f"MRI Scan — {pil_img.size[0]} × "
                    f"{pil_img.size[1]} px"
                ),
                use_container_width=True
            )

        else:

            st.markdown("""
            <div style="
                text-align:center;
                color:#7183a1;
                font-size:.88rem;
                margin-top:10px;
            ">
                JPG • JPEG • PNG
                <br>
                Maximum clarity is recommended
            </div>
            """, unsafe_allow_html=True)


# ---------------------------------------------------------
# Result Card
# ---------------------------------------------------------

with col_result:

    with st.container(border=True):

        st.markdown("""
        <div class="section-title">
            <span>✦</span>
            Analysis Result
        </div>
        """, unsafe_allow_html=True)

        if uploaded_file is None:

            st.markdown("""
            <div class="result-placeholder">

                <div class="placeholder-icon">
                    🧠
                </div>

                <h2 class="result-heading">
                    Awaiting MRI Scan
                </h2>

                <p>
                    Upload a brain MRI image to see
                    the classification results here.
                </p>

            </div>
            """, unsafe_allow_html=True)

        else:

            # Image preprocessing
            processed_input = prepare_image(pil_img)

            # Prediction
            with st.spinner("Analyzing MRI scan..."):

                probs = model.predict(
                    processed_input,
                    verbose=0
                )[0]

            pred_idx = int(np.argmax(probs))

            pred_class = CLASS_NAMES[pred_idx]

            pred_conf = float(probs[pred_idx]) * 100

            info = CLASS_INFO[pred_class]

            # Result image + prediction
            result_img_col, result_info_col = st.columns(
                [1, 1],
                gap="medium"
            )

            with result_img_col:

                st.image(
                    pil_img,
                    use_container_width=True
                )

                st.caption("Analyzed MRI Scan")

            with result_info_col:

                st.markdown(
                    f"""
                    <div class="result-badge">

                        <div class="result-icon">
                            {info['icon']}
                        </div>

                        <div>
                            {html.escape(info['title'])}
                        </div>

                    </div>

                    <div class="result-confidence">
                        Confidence:
                        <strong>{pred_conf:.2f}%</strong>
                    </div>

                    <div class="result-status">
                        {html.escape(info['badge'])}
                    </div>

                    <div class="result-description">
                        {html.escape(info['description'])}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Probability distribution
            st.markdown(
                render_probability_bars(probs),
                unsafe_allow_html=True
            )


# =========================================================
# 10. MODEL PERFORMANCE SECTION
# =========================================================

st.markdown(
    '<div class="benchmark-title">📊 Model Performance</div>',
    unsafe_allow_html=True
)


# Main model metrics
metric1, metric2, metric3 = st.columns(3)

with metric1:
    render_metric("Test Accuracy", "95.90%")

with metric2:
    render_metric("Macro F1-Score", "0.9579")

with metric3:
    render_metric("Test Loss", "0.3566")


# =========================================================
# 11. BENCHMARK & CLASS METRICS
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2 = st.tabs([
    "🏆 Model Benchmark Overview",
    "📈 ResNet50 Per-Class Metrics"
])


with tab1:

    st.markdown(
        "### Architecture Comparison"
    )

    st.caption(
        "Comparison of the evaluated deep learning architectures "
        "on the test dataset."
    )

    benchmark_df = pd.DataFrame(
        BENCHMARK_SUMMARY
    )

    st.dataframe(
        benchmark_df,
        use_container_width=True,
        hide_index=True
    )


with tab2:

    st.markdown(
        "### ResNet50 Classification Metrics"
    )

    st.caption(
        "Per-class precision, recall, F1-score, and support."
    )

    metrics_df = pd.DataFrame(
        METRICS_DATA
    )

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 12. DISCLAIMER & FOOTER
# =========================================================

st.markdown("""
<div class="disclaimer">

    ⚠️ <strong>Medical Disclaimer:</strong>

    This application is developed for educational and
    research demonstration purposes only. It is not a
    substitute for professional medical diagnosis,
    clinical evaluation, or medical advice.

</div>

<div class="footer">

    BrainCare AI • Deep Learning MRI Classification
    <br>
    Powered by Fine-Tuned ResNet50

</div>
""", unsafe_allow_html=True)
