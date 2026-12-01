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


# ---------------------------------------------------------
# Table Styling
# ---------------------------------------------------------
def style_table(df: pd.DataFrame, highlight_first: bool = False):
    """Apply a consistent dark navy / cyan style to Streamlit tables."""

    def row_style(row):
        if highlight_first and row.name == 0:
            background = "#173B50"
            foreground = "#7DD3FC"
            weight = "700"
        elif row.name % 2 == 0:
            background = "#10243D"
            foreground = "#E2EAF2"
            weight = "500"
        else:
            background = "#0C1D32"
            foreground = "#CBD5E1"
            weight = "500"

        return [
            (
                f"background-color: {background}; "
                f"color: {foreground}; "
                f"font-weight: {weight}; "
                "border-bottom: 1px solid #263E55;"
            )
            for _ in row
        ]

    table_styles = [
        {
            "selector": "th",
            "props": [
                ("background-color", "#1A3655"),
                ("color", "#7DD3FC"),
                ("font-weight", "700"),
                ("font-size", "13px"),
                ("padding", "13px 12px"),
                ("border-bottom", "2px solid #256080"),
                ("text-align", "center"),
            ],
        },
        {
            "selector": "td",
            "props": [
                ("padding", "12px"),
                ("font-size", "12px"),
                ("text-align", "center"),
            ],
        },
        {
            "selector": "table",
            "props": [
                ("border-collapse", "separate"),
                ("border-spacing", "0"),
                ("border-radius", "10px"),
                ("overflow", "hidden"),
                ("border", "1px solid #263E55"),
                ("width", "100%"),
            ],
        },
    ]

    return (
        df.style
        .apply(row_style, axis=1)
        .set_table_styles(table_styles)
        .format({
            col: "{:.4f}"
            for col in ["Test Loss", "Macro F1", "Precision", "Recall", "F1-Score"]
            if col in df.columns
        })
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

    /* Improved 3D-style brain illustration */
    .brain-svg-wrap {
        flex-shrink: 0;
        width: 145px;
        height: 145px;
        border-radius: 28px;
        background:
            radial-gradient(
                circle at 50% 35%,
                rgba(56, 189, 248, 0.20),
                rgba(15, 37, 68, 0.15) 65%
            );
        border: 1px solid rgba(125, 211, 252, 0.30);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow:
            inset 0 1px 15px rgba(125, 211, 252, 0.10),
            0 12px 30px rgba(0, 0, 0, 0.25);
        position: relative;
        overflow: hidden;
    }

    .brain-svg-wrap::before {
        content: "";
        position: absolute;
        width: 90px;
        height: 90px;
        border-radius: 50%;
        background: rgba(56, 189, 248, 0.12);
        filter: blur(30px);
    }

    .brain-svg-wrap svg {
        position: relative;
        z-index: 1;
        filter: drop-shadow(0 7px 8px rgba(0, 0, 0, 0.25));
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

    /* DataFrame theme: dark rows, clear headers, readable text */
    [data-testid="stDataFrame"] {
        border: 1px solid #263E55;
        border-radius: 12px;
        overflow: hidden;
        background: #0C1D32;
    }

    [data-testid="stDataFrame"] [role="columnheader"] {
        background: #1A3655 !important;
        color: #7DD3FC !important;
        font-weight: 700 !important;
    }

    [data-testid="stDataFrame"] [role="gridcell"] {
        color: #E2EAF2 !important;
    }

    [data-testid="stDataFrame"] [role="row"]:nth-child(even) [role="gridcell"] {
        background: #10243D !important;
    }

    [data-testid="stDataFrame"] [role="row"]:nth-child(odd) [role="gridcell"] {
        background: #0C1D32 !important;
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

        .brain-svg-wrap {
            width: 125px;
            height: 125px;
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
            <svg width="116" height="116"
                 viewBox="0 0 120 120"
                 fill="none"
                 xmlns="http://www.w3.org/2000/svg">

                <defs>
                    <linearGradient id="brainLeft" x1="20" y1="15" x2="58" y2="100"
                                    gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#BAE6FD"/>
                        <stop offset="35%" stop-color="#38BDF8"/>
                        <stop offset="75%" stop-color="#1685C5"/>
                        <stop offset="100%" stop-color="#164E85"/>
                    </linearGradient>

                    <linearGradient id="brainRight" x1="65" y1="15" x2="100" y2="100"
                                    gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#E0F2FE"/>
                        <stop offset="35%" stop-color="#60C9F2"/>
                        <stop offset="75%" stop-color="#258FCB"/>
                        <stop offset="100%" stop-color="#164E85"/>
                    </linearGradient>

                    <filter id="brainShadow" x="5" y="5" width="110" height="110">
                        <feGaussianBlur stdDeviation="4"/>
                    </filter>
                </defs>

                <ellipse cx="60" cy="101" rx="35" ry="7"
                         fill="#020817" opacity=".45"
                         filter="url(#brainShadow)"/>

                <!-- Left hemisphere -->
                <path
                    d="M58 20
                       C51 12 39 13 32 20
                       C22 20 17 29 19 38
                       C11 44 13 57 19 63
                       C14 73 21 83 29 86
                       C30 96 43 101 52 94
                       L59 89 Z"
                    fill="url(#brainLeft)"
                    stroke="#BAE6FD"
                    stroke-width="1.5"
                    stroke-linejoin="round"
                />

                <!-- Right hemisphere -->
                <path
                    d="M62 20
                       C69 12 81 13 88 20
                       C98 20 103 29 101 38
                       C109 44 107 57 101 63
                       C106 73 99 83 91 86
                       C90 96 77 101 68 94
                       L61 89 Z"
                    fill="url(#brainRight)"
                    stroke="#BAE6FD"
                    stroke-width="1.5"
                    stroke-linejoin="round"
                />

                <path d="M60 19 C58 39 62 64 60 94"
                      stroke="#E0F2FE"
                      stroke-width="2.2"
                      stroke-linecap="round"
                      opacity=".85"/>

                <!-- Left folds -->
                <g stroke="#E0F2FE" stroke-width="2"
                   stroke-linecap="round" opacity=".8">
                    <path d="M29 31 C37 25 43 30 45 37"/>
                    <path d="M20 48 C28 43 36 46 39 53"/>
                    <path d="M24 67 C32 62 40 65 43 72"/>
                    <path d="M35 84 C42 79 49 81 52 87"/>
                    <path d="M43 22 C49 27 49 32 47 37"/>
                    <path d="M31 57 C37 54 43 56 47 61"/>
                </g>

                <!-- Right folds -->
                <g stroke="#E0F2FE" stroke-width="2"
                   stroke-linecap="round" opacity=".8">
                    <path d="M91 31 C83 25 77 30 75 37"/>
                    <path d="M100 48 C92 43 84 46 81 53"/>
                    <path d="M96 67 C88 62 80 65 77 72"/>
                    <path d="M85 84 C78 79 71 81 68 87"/>
                    <path d="M77 22 C71 27 71 32 73 37"/>
                    <path d="M89 57 C83 54 77 56 73 61"/>
                </g>

                <!-- Highlights -->
                <path d="M31 24 C39 17 48 19 53 27"
                      stroke="white" stroke-width="3"
                      stroke-linecap="round" opacity=".55"/>
                <path d="M89 24 C81 17 72 19 67 27"
                      stroke="white" stroke-width="3"
                      stroke-linecap="round" opacity=".55"/>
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
    with st.container(border=True):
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
    with st.container(border=True):
        st.subheader("Analysis Result")

        if not uploaded:
            st.info(
                "Upload a brain MRI image on the left to see the classification here."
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
    st.dataframe(
        style_table(BENCHMARK, highlight_first=True),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.caption(
        "Per-class precision, recall, F1-score, and support."
    )
    st.dataframe(
        style_table(METRICS),
        use_container_width=True,
        hide_index=True,
    )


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


# ---------------------------------------------------------
# Table Styling
# ---------------------------------------------------------
def style_table(df: pd.DataFrame, highlight_first: bool = False):
    """Apply a consistent dark navy / cyan style to Streamlit tables."""

    def row_style(row):
        if highlight_first and row.name == 0:
            background = "#315f83"
            foreground = "#7DD3FC"
            weight = "700"
        elif row.name % 2 == 0:
            background = "#31577f"
            foreground = "#E2EAF2"
            weight = "500"
        else:
            background = "#294970"
            foreground = "#CBD5E1"
            weight = "500"

        return [
            (
                f"background-color: {background}; "
                f"color: {foreground}; "
                f"font-weight: {weight}; "
                "border-bottom: 1px solid #263E55;"
            )
            for _ in row
        ]

    table_styles = [
        {
            "selector": "th",
            "props": [
                ("background-color", "#287c9f"),
                ("color", "#FFFFFF"),
                ("font-weight", "700"),
                ("font-size", "13px"),
                ("padding", "13px 12px"),
                ("border-bottom", "2px solid #79dfff"),
                ("text-align", "center"),
            ],
        },
        {
            "selector": "td",
            "props": [
                ("padding", "12px"),
                ("font-size", "12px"),
                ("text-align", "center"),
            ],
        },
        {
            "selector": "table",
            "props": [
                ("border-collapse", "separate"),
                ("border-spacing", "0"),
                ("border-radius", "10px"),
                ("overflow", "hidden"),
                ("border", "1px solid #83c9ec"),
                ("width", "100%"),
            ],
        },
    ]

    return (
        df.style
        .apply(row_style, axis=1)
        .set_table_styles(table_styles)
        .format({
            col: "{:.4f}"
            for col in ["Test Loss", "Macro F1", "Precision", "Recall", "F1-Score"]
            if col in df.columns
        })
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
        background: radial-gradient(circle at 12% 8%, rgba(88, 212, 255, 0.22), transparent 32%), radial-gradient(circle at 88% 18%, rgba(167, 139, 250, 0.20), transparent 30%), linear-gradient(135deg, #19345f 0%, #244a78 48%, #263b70 100%);
        color: #f1f5f9;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    /* Clean Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1b3762 0%, #203f6c 100%) !important;
        border-right: 1px solid rgba(148, 163, 184, 0.16) !important;
    }

    /* Wide Hero Header */
    .bc-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        background: linear-gradient(120deg, #245b89 0%, #376ca0 42%, #6656a6 100%);
        border: 1px solid rgba(125, 211, 252, 0.25);
        border-radius: 22px;
        padding: 28px 34px;
        margin-bottom: 22px;
        box-shadow: 0 18px 42px rgba(56, 189, 248, 0.22), 0 0 28px rgba(167, 139, 250, 0.18);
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

    /* Improved 3D-style brain illustration */
    .brain-svg-wrap {
        flex-shrink: 0;
        width: 145px;
        height: 145px;
        border-radius: 28px;
        background:
            radial-gradient(
                circle at 50% 35%,
                rgba(56, 189, 248, 0.20),
                rgba(72, 111, 170, 0.25) 65%
            );
        border: 1px solid rgba(125, 211, 252, 0.30);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow:
            inset 0 1px 15px rgba(125, 211, 252, 0.10),
            0 12px 30px rgba(56, 189, 248, 0.22), 0 0 24px rgba(125, 211, 252, 0.18);
        position: relative;
        overflow: hidden;
    }

    .brain-svg-wrap::before {
        content: "";
        position: absolute;
        width: 90px;
        height: 90px;
        border-radius: 50%;
        background: rgba(56, 189, 248, 0.12);
        filter: blur(30px);
    }

    .brain-svg-wrap svg {
        position: relative;
        z-index: 1;
        filter: drop-shadow(0 0 12px rgba(103, 232, 249, 0.55)) drop-shadow(0 0 20px rgba(167, 139, 250, 0.35));
    }

    /* Readable text and luminous accents across Streamlit widgets */
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; }
    .stApp, .stApp p, .stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"] { color: #F4FAFF; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #FFFFFF !important; text-shadow: 0 0 18px rgba(125, 211, 252, 0.18); }
    .stCaption, [data-testid="stCaptionContainer"] { color: #D5E8FA !important; }
    input, textarea, [data-baseweb="select"] > div { background: #31577F !important; color: #FFFFFF !important; border-color: #8BDCF5 !important; }
    [data-testid="stFileUploader"] section { background: linear-gradient(135deg, #31577F, #46588C) !important; border: 1px dashed #8BE9FF !important; }
    [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color: #F4FAFF !important; }
    button[kind="secondary"], .stButton button { background: linear-gradient(100deg, #1CA6C9, #6875D8) !important; color: #FFFFFF !important; border: 1px solid rgba(190, 240, 255, .65) !important; box-shadow: 0 0 18px rgba(56, 189, 248, .22); }

    /* Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(135deg, #24466f 0%, #2b527d 55%, #3d4f83 100%) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 18px !important;
        padding: 16px 18px !important;
    }

    .res-box {
        background: linear-gradient(120deg, #2c5681, #344f86);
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
        background: linear-gradient(90deg, #42638d, #536c9c);
        border-radius: 999px;
        overflow: hidden;
    }

    .p-fill {
        height: 100%;
        background: linear-gradient(90deg, #22d3ee 0%, #38bdf8 45%, #a78bfa 100%); box-shadow: 0 0 12px rgba(56, 189, 248, 0.65), 0 0 22px rgba(167, 139, 250, 0.35);
        border-radius: 999px;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #24466f, #344f86);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 14px 18px;
    }

    div[data-testid="stMetric"] label {
        color: #d7e8fa !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    /* DataFrame theme: dark rows, clear headers, readable text */
    [data-testid="stDataFrame"] {
        border: 1px solid #263E55;
        border-radius: 12px;
        overflow: hidden;
        background: #2b4d78;
    }

    [data-testid="stDataFrame"] [role="columnheader"] {
        background: linear-gradient(100deg, #247ba0, #6257a5) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    [data-testid="stDataFrame"] [role="gridcell"] {
        color: #E2EAF2 !important;
    }

    [data-testid="stDataFrame"] [role="row"]:nth-child(even) [role="gridcell"] {
        background: #31577f !important;
    }

    [data-testid="stDataFrame"] [role="row"]:nth-child(odd) [role="gridcell"] {
        background: #294970 !important;
    }

    .bc-note {
        text-align: center;
        color: #d8e8fa;
        font-size: 0.82rem;
        margin-top: 22px;
        padding: 12px;
        border-radius: 12px;
        background: linear-gradient(135deg, #24466f, #344f86);
        border: 1px solid rgba(148, 163, 184, 0.14);
    }

    @media (max-width: 820px) {
        .bc-hero {
            flex-direction: column;
            text-align: center;
        }

        .brain-svg-wrap {
            width: 125px;
            height: 125px;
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
            <svg width="116" height="116"
                 viewBox="0 0 120 120"
                 fill="none"
                 xmlns="http://www.w3.org/2000/svg">

                <defs>
                    <linearGradient id="brainLeft" x1="20" y1="15" x2="58" y2="100"
                                    gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#F0FDFF"/>
                        <stop offset="32%" stop-color="#67E8F9"/>
                        <stop offset="72%" stop-color="#38BDF8"/>
                        <stop offset="100%" stop-color="#6366F1"/>
                    </linearGradient>

                    <linearGradient id="brainRight" x1="65" y1="15" x2="100" y2="100"
                                    gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#FFFFFF"/>
                        <stop offset="32%" stop-color="#A5F3FC"/>
                        <stop offset="72%" stop-color="#60A5FA"/>
                        <stop offset="100%" stop-color="#A78BFA"/>
                    </linearGradient>

                    <filter id="brainShadow" x="5" y="5" width="110" height="110">
                        <feGaussianBlur stdDeviation="4"/>
                    </filter>
                </defs>

                <ellipse cx="60" cy="101" rx="35" ry="7"
                         fill="#7dd3fc" opacity=".30"
                         filter="url(#brainShadow)"/>

                <!-- Left hemisphere -->
                <path
                    d="M58 20
                       C51 12 39 13 32 20
                       C22 20 17 29 19 38
                       C11 44 13 57 19 63
                       C14 73 21 83 29 86
                       C30 96 43 101 52 94
                       L59 89 Z"
                    fill="url(#brainLeft)"
                    stroke="#E0FBFF"
                    stroke-width="1.5"
                    stroke-linejoin="round"
                />

                <!-- Right hemisphere -->
                <path
                    d="M62 20
                       C69 12 81 13 88 20
                       C98 20 103 29 101 38
                       C109 44 107 57 101 63
                       C106 73 99 83 91 86
                       C90 96 77 101 68 94
                       L61 89 Z"
                    fill="url(#brainRight)"
                    stroke="#E0FBFF"
                    stroke-width="1.5"
                    stroke-linejoin="round"
                />

                <path d="M60 19 C58 39 62 64 60 94"
                      stroke="#F0FDFF"
                      stroke-width="2.2"
                      stroke-linecap="round"
                      opacity=".98"/>

                <!-- Left folds -->
                <g stroke="#F0FDFF" stroke-width="2"
                   stroke-linecap="round" opacity=".95">
                    <path d="M29 31 C37 25 43 30 45 37"/>
                    <path d="M20 48 C28 43 36 46 39 53"/>
                    <path d="M24 67 C32 62 40 65 43 72"/>
                    <path d="M35 84 C42 79 49 81 52 87"/>
                    <path d="M43 22 C49 27 49 32 47 37"/>
                    <path d="M31 57 C37 54 43 56 47 61"/>
                </g>

                <!-- Right folds -->
                <g stroke="#F0FDFF" stroke-width="2"
                   stroke-linecap="round" opacity=".95">
                    <path d="M91 31 C83 25 77 30 75 37"/>
                    <path d="M100 48 C92 43 84 46 81 53"/>
                    <path d="M96 67 C88 62 80 65 77 72"/>
                    <path d="M85 84 C78 79 71 81 68 87"/>
                    <path d="M77 22 C71 27 71 32 73 37"/>
                    <path d="M89 57 C83 54 77 56 73 61"/>
                </g>

                <!-- Highlights -->
                <path d="M31 24 C39 17 48 19 53 27"
                      stroke="white" stroke-width="3"
                      stroke-linecap="round" opacity=".82"/>
                <path d="M89 24 C81 17 72 19 67 27"
                      stroke="white" stroke-width="3"
                      stroke-linecap="round" opacity=".82"/>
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
    with st.container(border=True):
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
    with st.container(border=True):
        st.subheader("Analysis Result")

        if not uploaded:
            st.info(
                "Upload a brain MRI image on the left to see the classification here."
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
    st.dataframe(
        style_table(BENCHMARK, highlight_first=True),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.caption(
        "Per-class precision, recall, F1-score, and support."
    )
    st.dataframe(
        style_table(METRICS),
        use_container_width=True,
        hide_index=True,
    )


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
