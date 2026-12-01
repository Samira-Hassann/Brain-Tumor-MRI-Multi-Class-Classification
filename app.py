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
st.set_page_config(page_title="BrainCare AI", page_icon="🧠", layout="wide")

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_LOCAL_PATH = "ResNet50_best.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_INFO = {
    "glioma": ("Glioma Tumor", "Tumor Detected",
               "A tumor that occurs in the brain and spinal cord, originating from glial cells."),
    "meningioma": ("Meningioma Tumor", "Tumor Detected",
                   "A typically slow-growing tumor arising from the meninges, the membranes surrounding the brain and spinal cord."),
    "notumor": ("No Tumor (Normal)", "Normal Scan",
                "No distinct brain tumor pattern detected in the MRI scan."),
    "pituitary": ("Pituitary Tumor", "Tumor Detected",
                  "Abnormal growth in the pituitary gland, often affecting hormone regulation."),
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
# Light styling (kept small on purpose)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {background: linear-gradient(105deg,#edf3ff,#cfe3fb);
           border-radius: 24px; padding: 24px 32px; margin-bottom: 18px;}
    .hero h1 {margin: 0; color: #15366d; font-size: 2.4rem;}
    .hero h1 span {color: #3275d8;}
    .hero p {margin: 6px 0 0; color: #3b5584; letter-spacing: .1em; font-weight: 500;}
    .badge {display:inline-block; padding:6px 14px; border-radius:50px;
            font-weight:600; font-size:.85rem;}
    .badge.ok {background:#dff5e6; color:#1e7a43;}
    .badge.warn {background:#fde7e4; color:#a63a2b;}
    .disclaimer {background:#fff5dc; color:#82611e; border-radius:14px;
                 padding:12px 16px; font-size:.88rem; margin-top:18px;}
    </style>
    <div class="hero">
        <h1>🧠 BrainCare <span>AI</span></h1>
        <p>SCAN • DETECT • ANALYZE</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
def _is_valid_keras_file(path: str) -> bool:
    # .keras files are zip archives; a failed Drive download is usually an HTML page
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
    import io
    img = Image.open(io.BytesIO(image_bytes))
    return model.predict(prepare_image(img), verbose=0)[0]


# ---------------------------------------------------------
# Main UI
# ---------------------------------------------------------
st.write(
    "Upload a brain MRI scan for AI classification using a fine-tuned **ResNet50** "
    "model: **Glioma, Meningioma, Pituitary Tumor,** or **No Tumor**."
)

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("Upload MRI Scan")
        uploaded = st.file_uploader(
            "Choose MRI image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
        )
        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption=f"MRI Scan — {img.size[0]} × {img.size[1]} px", width="stretch")
        else:
            st.caption("JPG • JPEG • PNG")

with right:
    with st.container(border=True):
        st.subheader("Analysis Result")
        if not uploaded:
            st.info("Upload a brain MRI image to see the classification here.")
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

            st.markdown(f"### {title}")
            st.metric("Confidence", f"{probs[idx] * 100:.2f}%")
            css = "ok" if cls == "notumor" else "warn"
            st.markdown(f'<span class="badge {css}">{badge}</span>', unsafe_allow_html=True)
            st.write(desc)

            st.markdown("**Class probabilities**")
            for i in np.argsort(probs)[::-1]:
                st.progress(float(probs[i]), text=f"{CLASS_NAMES[i]} — {probs[i] * 100:.2f}%")

# ---------------------------------------------------------
# Model performance
# ---------------------------------------------------------
st.markdown("## Model Performance")
c1, c2, c3 = st.columns(3)
c1.metric("Test Accuracy", "95.90%")
c2.metric("Macro F1-Score", "0.9579")
c3.metric("Test Loss", "0.3566")

tab1, tab2 = st.tabs(["🏆 Model Benchmark", "📈 ResNet50 Per-Class Metrics"])
with tab1:
    st.caption("Comparison of the evaluated architectures on the test dataset.")
    st.dataframe(BENCHMARK, width="stretch", hide_index=True)
with tab2:
    st.caption("Per-class precision, recall, F1-score, and support.")
    st.dataframe(METRICS, width="stretch", hide_index=True)

st.markdown(
    '<div class="disclaimer">⚠️ <strong>Medical Disclaimer:</strong> This application is for '
    "educational and research demonstration only. It is not a substitute for professional "
    "medical diagnosis, clinical evaluation, or medical advice.</div>",
    unsafe_allow_html=True,
)
st.caption("BrainCare AI • Deep Learning MRI Classification • Powered by fine-tuned ResNet50")
