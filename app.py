import os
import gdown
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Brain Tumor MRI Classifier | Deep Learning Benchmark",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Constants & Model Download Config
# ---------------------------------------------------------
MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_URL = f"https://drive.google.com/uc?id={MODEL_FILE_ID}"
MODEL_LOCAL_PATH = "ResNet50_best.keras"
IMG_SIZE = (224, 224)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_INFO = {
    "glioma": {
        "title": "Glioma Tumor",
        "badge": "🟠 Tumor Detected",
        "description": "A type of tumor that occurs in the brain and spinal cord, originating from glial cells.",
        "test_f1": "0.9220",
        "test_precision": "0.9970",
        "test_recall": "0.8575",
    },
    "meningioma": {
        "title": "Meningioma Tumor",
        "badge": "🟡 Tumor Detected",
        "description": "A typically slow-growing tumor arising from the meninges, the membranes that surround the brain and spinal cord.",
        "test_f1": "0.9510",
        "test_precision": "0.9282",
        "test_recall": "0.9749",
    },
    "notumor": {
        "title": "No Tumor (Normal)",
        "badge": "🟢 Normal Scan",
        "description": "No distinct brain tumor pattern detected in the MRI scan.",
        "test_f1": "0.9697",
        "test_precision": "0.9412",
        "test_recall": "1.0000",
    },
    "pituitary": {
        "title": "Pituitary Tumor",
        "badge": "🔵 Tumor Detected",
        "description": "Abnormal growths that develop in the pituitary gland, often affecting hormone regulation.",
        "test_f1": "0.9889",
        "test_precision": "0.9780",
        "test_recall": "1.0000",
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


# ---------------------------------------------------------
# Model Loading with Caching
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Downloading & loading fine-tuned ResNet50 model...")
def load_resnet_model() -> tf.keras.Model:
    if not os.path.exists(MODEL_LOCAL_PATH):
        gdown.download(MODEL_URL, MODEL_LOCAL_PATH, quiet=False)

    if not os.path.exists(MODEL_LOCAL_PATH) or os.path.getsize(MODEL_LOCAL_PATH) == 0:
        raise RuntimeError(
            "Failed to download the model file from Google Drive. "
            "Please verify that link sharing is set to 'Anyone with the link can view'."
        )

    model = tf.keras.models.load_model(MODEL_LOCAL_PATH, compile=False)
    return model


def prepare_image(image: Image.Image) -> np.ndarray:
    rgb_image = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.array(rgb_image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.title("🧠 Brain MRI Classifier")
    st.markdown("**Active Inference Model:** Fine-Tuned `ResNet50`")
    st.markdown("**Benchmarked Models:** `Custom CNN`, `ResNet50`, `DenseNet121`, `EfficientNetB0`")
    st.markdown("**Input Size:** `224 × 224` RGB")
    st.markdown("**Classes:** `glioma`, `meningioma`, `notumor`, `pituitary`")

    st.divider()
    st.subheader("📊 ResNet50 Test Metrics")
    st.metric("Test Accuracy", "95.90%")
    st.metric("Macro F1-Score", "0.9579")
    st.metric("Test Loss", "0.3566")

    st.divider()
    st.caption(
        "⚠️ **Disclaimer:** This application is built for educational and research "
        "demonstration purposes only and is not a substitute for clinical diagnosis."
    )

# ---------------------------------------------------------
# Main Header
# ---------------------------------------------------------
st.title("🧠 Brain Tumor MRI Multi-Class Classification")
st.markdown(
    "Upload a brain MRI scan (**JPG / JPEG / PNG**) to classify it into **Glioma**, "
    "**Meningioma**, **Pituitary Tumor**, or **No Tumor** using our top-performing "
    "fine-tuned **ResNet50** model from our multi-architecture benchmark."
)

try:
    model = load_resnet_model()
except Exception as exc:
    st.error(f"Error loading model: {exc}")
    st.stop()

# ---------------------------------------------------------
# Upload & Inference Section
# ---------------------------------------------------------
col_upload, col_result = st.columns([1, 1.35], gap="large")

with col_upload:
    st.subheader("📤 Upload MRI Scan")
    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file)
        st.image(
            pil_img,
            caption=f"Uploaded Scan ({pil_img.size[0]}×{pil_img.size[1]} px, Mode: {pil_img.mode})",
            use_container_width=True,
        )
    else:
        st.info("👆 Upload a brain MRI image on the left to run inference.")

with col_result:
    st.subheader("🔍 Prediction & Confidence")

    if uploaded_file is not None:
        with st.spinner("Analyzing MRI scan..."):
            processed_input = prepare_image(pil_img)
            probs = model.predict(processed_input, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        pred_conf = float(probs[pred_idx]) * 100.0
        info = CLASS_INFO[pred_class]

        st.success(f"**Predicted Class:** `{pred_class}` — {info['badge']}")

        m1, m2, m3 = st.columns(3)
        m1.metric("Top Prediction", info["title"])
        m2.metric("Confidence", f"{pred_conf:.2f}%")
        m3.metric("Class Test F1", info["test_f1"])

        st.markdown(f"**Clinical Notes:** {info['description']}")

        st.markdown("#### Class Probability Distribution")
        prob_df = pd.DataFrame(
            {
                "Class": CLASS_NAMES,
                "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
            }
        ).sort_values("Probability (%)", ascending=False)

        st.bar_chart(prob_df.set_index("Class"), height=240)
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# Benchmark & Per-Class Reference Tables
# ---------------------------------------------------------
st.divider()
tab1, tab2 = st.tabs(["🏆 Model Benchmark Overview", "📈 ResNet50 Per-Class Metrics"])

with tab1:
    st.dataframe(pd.DataFrame(BENCHMARK_SUMMARY), use_container_width=True, hide_index=True)

with tab2:
    metrics_df = pd.DataFrame(
        [
            {"Class": "glioma", "Precision": 0.9970, "Recall": 0.8575, "F1-Score": 0.9220, "Support": 386},
            {"Class": "meningioma", "Precision": 0.9282, "Recall": 0.9749, "F1-Score": 0.9510, "Support": 398},
            {"Class": "notumor", "Precision": 0.9412, "Recall": 1.0000, "F1-Score": 0.9697, "Support": 400},
            {"Class": "pituitary", "Precision": 0.9780, "Recall": 1.0000, "F1-Score": 0.9889, "Support": 400},
        ]
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
