import os
import zipfile
from pathlib import Path

import gdown
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input

# -------------------- Model configuration --------------------
MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_LOCAL_PATH = "ResNet50_best.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_INFO = {
    "glioma": {
        "title": "Glioma Tumor",
        "status": "Tumor pattern detected",
        "description": "A tumor that occurs in the brain and spinal cord, originating from glial cells.",
    },
    "meningioma": {
        "title": "Meningioma Tumor",
        "status": "Tumor pattern detected",
        "description": "A typically slow-growing tumor arising from the meninges, the membranes surrounding the brain and spinal cord.",
    },
    "notumor": {
        "title": "No Tumor (Normal)",
        "status": "No tumor pattern detected",
        "description": "No distinct brain tumor pattern detected in the MRI scan.",
    },
    "pituitary": {
        "title": "Pituitary Tumor",
        "status": "Tumor pattern detected",
        "description": "Abnormal growth in the pituitary gland, often affecting hormone regulation.",
    },
}

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="BrainCare AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -------------------- Styling --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #142B3B;
        --teal: #168F91;
        --teal-dark: #107477;
        --muted: #71818C;
        --line: #E5ECEF;
        --surface: #F6F9FA;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #F5F8F9;
        color: var(--navy);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
        max-width: 1120px;
        padding-top: 1.7rem;
        padding-bottom: 2.5rem;
    }
    #MainMenu, footer { visibility: hidden; }
    .brand {
        display:flex; align-items:center; gap:12px;
    }
    .brand-mark {
        width:44px; height:44px; border-radius:14px;
        display:flex; align-items:center; justify-content:center;
        background:#E3F2F1; color:var(--teal); font-size:23px;
    }
    .brand-name {
        color:var(--navy); font-family:'Manrope',sans-serif;
        font-size:19px; font-weight:800; letter-spacing:-.5px;
        line-height:1.15;
    }
    .brand-sub {
        color:#81919A; font-size:9px; font-weight:700;
        letter-spacing:2px; margin-top:4px;
    }
    .top-status {
        display:inline-flex; align-items:center; gap:7px;
        border:1px solid #DCECE8; background:#F0F8F5;
        color:#367C69; border-radius:30px; padding:7px 12px;
        font-size:11px; font-weight:700;
    }
    .status-dot {
        width:7px; height:7px; border-radius:50%; background:#39A982;
    }
    .hero { padding:38px 0 22px; }
    .eyebrow {
        color:var(--teal); font-size:10px; font-weight:800;
        letter-spacing:2.1px; text-transform:uppercase; margin-bottom:10px;
    }
    .hero-title {
        color:var(--navy); font-family:'Manrope',sans-serif;
        font-size:clamp(30px,4vw,43px); line-height:1.12;
        letter-spacing:-1.8px; font-weight:800; margin:0;
    }
    .hero-copy {
        color:var(--muted); font-size:14px; line-height:1.7;
        max-width:600px; margin-top:12px;
    }
    .panel {
        background:#FFFFFF; border:1px solid var(--line);
        border-radius:20px; padding:23px;
        box-shadow:0 8px 30px rgba(20,43,59,.035);
    }
    .panel-title {
        color:var(--navy); font-family:'Manrope',sans-serif;
        font-weight:800; font-size:15px; margin-bottom:4px;
    }
    .panel-sub { color:var(--muted); font-size:12px; line-height:1.6; }
    .upload-hint {
        background:#F5FAFA; border:1px dashed #A9D2D0;
        border-radius:15px; padding:15px; text-align:center;
        color:#66818A; font-size:12px; margin-top:8px;
    }
    [data-testid="stFileUploader"] {
        background:#F8FBFB; border:1px dashed #B8D8D6;
        border-radius:14px; padding:12px;
    }
    [data-testid="stFileUploader"] section {
        border:0; padding:5px;
    }
    [data-testid="stFileUploader"] button {
        border:1px solid #D6E5E5; border-radius:9px;
        color:var(--teal-dark); background:white; font-weight:700;
    }
    .stButton > button {
        width:100%; border:0; border-radius:11px;
        background:var(--teal); color:white; font-weight:700;
        padding: .72rem 1rem; min-height:45px;
        transition:all .2s ease;
    }
    .stButton > button:hover {
        background:var(--teal-dark); color:white;
        border:0; box-shadow:0 5px 14px rgba(22,143,145,.18);
    }
    .result-label {
        color:var(--teal); font-size:10px; font-weight:800;
        letter-spacing:1.8px; text-transform:uppercase;
    }
    .result-name {
        color:var(--navy); font-family:'Manrope',sans-serif;
        font-size:25px; font-weight:800; letter-spacing:-.7px;
        margin:7px 0 5px;
    }
    .result-status {
        display:inline-block; border-radius:30px; padding:6px 10px;
        background:#EAF5F2; color:#367C69; font-size:10px; font-weight:800;
    }
    .result-description {
        color:#657781; font-size:12px; line-height:1.7; margin-top:14px;
    }
    .confidence-card {
        background:#F5F9FA; border:1px solid #E8EFF1;
        border-radius:13px; padding:13px 15px; margin-top:17px;
    }
    .confidence-number {
        color:var(--teal-dark); font-family:'Manrope',sans-serif;
        font-size:26px; font-weight:800;
    }
    .metric-label { color:#81919A; font-size:10px; font-weight:700; letter-spacing:1px; }
    .prob-row { margin-top:13px; }
    .prob-head {
        display:flex; justify-content:space-between; gap:10px;
        color:#526671; font-size:11px; font-weight:700; margin-bottom:6px;
    }
    .empty-state {
        min-height:330px; display:flex; flex-direction:column;
        align-items:center; justify-content:center; text-align:center;
        background:#F8FAFB; border:1px dashed #DCE6E9;
        border-radius:16px; padding:25px;
    }
    .empty-icon {
        width:58px; height:58px; border-radius:18px;
        display:flex; align-items:center; justify-content:center;
        background:#E7F3F2; font-size:27px; margin-bottom:15px;
    }
    .empty-title { color:var(--navy); font-weight:800; font-size:15px; }
    .empty-copy { color:var(--muted); font-size:12px; line-height:1.7; max-width:280px; margin-top:7px; }
    .footer {
        border-top:1px solid #E3EAED; margin-top:26px; padding-top:15px;
        display:flex; justify-content:space-between; gap:12px;
        color:#89979F; font-size:10px; line-height:1.6;
    }
    div[data-testid="stImage"] img { border-radius:14px; }
    @media (max-width: 700px) {
        .block-container { padding-left:1rem; padding-right:1rem; }
        .hero { padding-top:28px; }
        .panel { padding:17px; }
        .footer { flex-direction:column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Model loading and inference --------------------
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = Path(MODEL_LOCAL_PATH)

    if not model_path.exists() or not zipfile.is_zipfile(model_path):
        downloaded = gdown.download(
            id=MODEL_FILE_ID,
            output=str(model_path),
            quiet=False,
            fuzzy=True,
        )
        if not downloaded or not model_path.exists() or not zipfile.is_zipfile(model_path):
            raise RuntimeError("The model file could not be downloaded or is invalid.")

    return tf.keras.models.load_model(str(model_path), compile=False)


def preprocess_image(image: Image.Image):
    image = (
        ImageOps.exif_transpose(image)
        .convert("RGB")
        .resize(IMG_SIZE, Image.Resampling.BILINEAR)
    )
    arr = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
    return preprocess_input(arr)


def predict(image: Image.Image, model):
    processed = preprocess_image(image)
    predictions = model.predict(processed, verbose=0)[0]

    if len(predictions) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} outputs, but received {len(predictions)}."
        )

    predicted_index = int(np.argmax(predictions))
    return CLASS_NAMES[predicted_index], predictions


# -------------------- Header --------------------
header_left, header_right = st.columns([3, 1], vertical_alignment="center")
with header_left:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">✳</div>
            <div>
                <div class="brand-name">BrainCare AI</div>
                <div class="brand-sub">BRAIN MRI INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown(
        '<div style="text-align:right"><span class="top-status"><span class="status-dot"></span> SYSTEM READY</span></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-powered MRI screening</div>
        <h1 class="hero-title">Understand your MRI.<br>In a clearer way.</h1>
        <div class="hero-copy">
            Upload a brain MRI image to view the model's predicted class
            and its confidence scores.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------- Main workspace --------------------
left, right = st.columns([0.92, 1.08], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Upload MRI scan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-sub">Choose a clear brain MRI image to begin the analysis.</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            uploaded_image = Image.open(uploaded_file)
            uploaded_image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
            st.image(uploaded_image, caption="Uploaded MRI scan", use_container_width=True)
            analyze = st.button("Analyze MRI", type="primary")
        except Exception:
            uploaded_image = None
            analyze = False
            st.error("This image could not be opened. Please upload a valid JPG or PNG.")
    else:
        uploaded_image = None
        analyze = False
        st.markdown(
            """
            <div class="empty-state" style="min-height:235px;margin-top:14px">
                <div class="empty-icon">＋</div>
                <div class="empty-title">Your scan goes here</div>
                <div class="empty-copy">JPG or PNG · Brain MRI image</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Analyze MRI", disabled=True)

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Analysis result</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-sub">Your model prediction and class confidence.</div>',
        unsafe_allow_html=True,
    )

    if "prediction_result" not in st.session_state:
        st.session_state.prediction_result = None

    if analyze and uploaded_image is not None:
        try:
            with st.spinner("Analyzing MRI scan..."):
                model = load_model()
                predicted_class, scores = predict(uploaded_image, model)
                st.session_state.prediction_result = {
                    "class": predicted_class,
                    "scores": np.asarray(scores, dtype=float).tolist(),
                }
        except Exception as exc:
            st.session_state.prediction_result = None
            st.error(f"Analysis failed: {exc}")

    result = st.session_state.prediction_result

    if result is not None:
        predicted_class = result["class"]
        scores = result["scores"]
        info = CLASS_INFO[predicted_class]
        confidence = float(scores[CLASS_NAMES.index(predicted_class)])

        st.markdown(
            f"""
            <div style="padding-top:22px">
                <div class="result-label">Predicted category</div>
                <div class="result-name">{info['title']}</div>
                <span class="result-status">{info['status']}</span>
                <div class="result-description">{info['description']}</div>
                <div class="confidence-card">
                    <div class="metric-label">MODEL CONFIDENCE</div>
                    <div class="confidence-number">{confidence * 100:.2f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="margin-top:22px;color:#142B3B;font-size:12px;font-weight:800">Class probabilities</div>',
            unsafe_allow_html=True,
        )
        for class_name, score in zip(CLASS_NAMES, scores):
            value = float(score)
            st.markdown(
                f'<div class="prob-row"><div class="prob-head"><span>{CLASS_INFO[class_name]["title"]}</span><span>{value * 100:.2f}%</span></div></div>',
                unsafe_allow_html=True,
            )
            st.progress(float(np.clip(value, 0.0, 1.0)))
    else:
        st.markdown(
            """
            <div class="empty-state" style="margin-top:18px">
                <div class="empty-icon">⌁</div>
                <div class="empty-title">Your results will appear here</div>
                <div class="empty-copy">
                    Upload an MRI scan and select Analyze MRI to see the predicted category
                    and confidence scores.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------- Footer --------------------
st.markdown(
    """
    <div class="footer">
        <span>BrainCare AI · ResNet50 model</span>
        <span>For educational and research purposes only. Not a medical diagnosis or medical advice.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
