
import os
import html

import gdown
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image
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
# 2. MODEL CONFIGURATION
# =========================================================

MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_URL = f"https://drive.google.com/uc?id={MODEL_FILE_ID}"
MODEL_LOCAL_PATH = "ResNet50_best.keras"

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary",
]


# =========================================================
# 3. CLASS INFORMATION
# =========================================================

CLASS_INFO = {
    "glioma": {
        "title": "Glioma Tumor",
        "badge": "Tumor Detected",
        "description": (
            "A type of tumor that occurs in the brain and spinal cord, "
            "originating from glial cells."
        ),
        "test_f1": "0.9220",
        "test_precision": "0.9970",
        "test_recall": "0.8575",
    },

    "meningioma": {
        "title": "Meningioma Tumor",
        "badge": "Tumor Detected",
        "description": (
            "A typically slow-growing tumor arising from the meninges, "
            "the membranes that surround the brain and spinal cord."
        ),
        "test_f1": "0.9510",
        "test_precision": "0.9282",
        "test_recall": "0.9749",
    },

    "notumor": {
        "title": "No Tumor (Normal)",
        "badge": "Normal Scan",
        "description": (
            "No distinct brain tumor pattern detected in the MRI scan."
        ),
        "test_f1": "0.9697",
        "test_precision": "0.9412",
        "test_recall": "1.0000",
    },

    "pituitary": {
        "title": "Pituitary Tumor",
        "badge": "Tumor Detected",
        "description": (
            "Abnormal growths that develop in the pituitary gland, "
            "often affecting hormone regulation."
        ),
        "test_f1": "0.9889",
        "test_precision": "0.9780",
        "test_recall": "1.0000",
    },
}


# =========================================================
# 4. BENCHMARK DATA
# =========================================================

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
# 5. CUSTOM CSS
# =========================================================

st.html("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap'
);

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
        #eef5ff 0%,
        #e8f1ff 60%,
        #dceaff 100%
    );
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1460px;
    padding: 0 2.1rem 2rem;
}

/* =========================================
   HEADER
========================================= */

.hero {
    position: relative;
    overflow: hidden;

    width: calc(100% + 4.2rem);
    margin-left: -2.1rem;
    margin-right: -2.1rem;
    margin-top: -1rem;
    margin-bottom: 25px;

    min-height: 185px;
    padding: 20px 5%;

    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;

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
    width: 62%;
    height: 190px;
    left: -5%;
    bottom: -110px;

    background: rgba(255,255,255,.45);
    border-radius: 50%;
    transform: rotate(-8deg);
}

.hero::after {
    content: "";
    position: absolute;
    width: 55%;
    height: 170px;
    right: -8%;
    bottom: -115px;

    background: rgba(110,165,235,.25);
    border-radius: 50%;
}

.brand {
    position: relative;
    z-index: 2;

    display: flex;
    align-items: center;
    gap: 17px;
}

.brand-icon {
    width: 100px;
    height: 110px;
    flex-shrink: 0;
}

.brand-title {
    margin: 0;

    font-size: clamp(2rem, 4vw, 3.2rem);
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -1px;

    color: var(--navy);
}

.brand-title span {
    color: var(--blue);
}

.brand-subtitle {
    margin-top: 7px;
    color: #26406f;

    font-size: 1rem;
    font-weight: 500;
    letter-spacing: .12em;
}

.hero-right {
    position: relative;
    z-index: 2;

    display: flex;
    align-items: center;
    gap: 22px;
}

.tagline {
    color: #24427a;
    font-size: 1.2rem;
    font-style: italic;
    white-space: nowrap;
}

.tagline span {
    color: var(--blue);
}

.hero-brain {
    width: 155px;
    height: 145px;
    filter: drop-shadow(0 10px 12px rgba(47,111,224,.2));
}

/* =========================================
   INTRO
========================================= */

.intro {
    color: var(--muted);
    font-size: .96rem;
    line-height: 1.8;
    margin-bottom: 20px;
}

.intro strong {
    color: var(--navy);
}

/* =========================================
   MAIN CARDS
========================================= */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(250,252,255,.9) !important;

    border: 1px solid rgba(255,255,255,.95) !important;
    border-radius: 34px !important;

    padding: 20px !important;

    box-shadow:
        0 2px 0 rgba(255,255,255,.95) inset,
        0 15px 45px -25px rgba(47,111,224,.28),
        0 4px 16px rgba(47,111,224,.05);
}

/* =========================================
   SECTION LABEL
========================================= */

.section-title {
    display: inline-flex;
    align-items: center;
    gap: 11px;

    background: #e3edfd;
    color: var(--navy);

    padding: 10px 24px;
    border-radius: 50px;

    font-size: 1.18rem;
    font-weight: 600;

    margin-bottom: 15px;
}

.section-title svg {
    width: 25px;
    height: 25px;
}

/* =========================================
   UPLOAD ILLUSTRATION
========================================= */

.upload-frame {
    min-height: 365px;

    border: 2px dashed #b6cfe3;
    border-radius: 28px;

    background: rgba(255,255,255,.35);

    padding: 22px 18px;

    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;

    text-align: center;
}

.upload-art {
    width: 205px;
    height: 175px;
    margin-bottom: 8px;
}

.upload-heading {
    color: var(--navy);
    font-size: 1.75rem;
    font-weight: 600;
    margin: 0;
}

.upload-description {
    max-width: 34ch;
    color: var(--muted);
    font-size: 1rem;
    line-height: 1.65;
    margin: 8px auto 15px;
}

.upload-caption {
    color: #7c8da9;
    font-size: .83rem;
    margin-top: 10px;
}

/* =========================================
   STREAMLIT FILE UPLOADER
========================================= */

[data-testid="stFileUploader"] {
    width: 100%;
    margin-top: 8px;
}

[data-testid="stFileUploader"] section {
    background: #f0f6ff;
    border: 2px dashed #b6cfe3;
    border-radius: 22px;
    padding: 15px;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--blue);
    background: #eaf3ff;
}

[data-testid="stFileUploader"] button {
    background: linear-gradient(
        100deg,
        #2d65d2,
        #4ca9e9
    );

    color: white;
    border: none;
    border-radius: 50px;
    font-weight: 600;
}

[data-testid="stFileUploader"] small {
    color: var(--muted);
}

/* =========================================
   PREVIEW IMAGE
========================================= */

[data-testid="stImage"] img {
    border-radius: 20px;
    box-shadow: 0 15px 30px -14px rgba(20,52,107,.35);
}

/* =========================================
   RESULT CARD
========================================= */

.result-placeholder {
    min-height: 310px;

    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;

    text-align: center;
    color: var(--muted);
    padding: 20px;
}

.placeholder-art {
    width: 175px;
    height: 175px;
    margin-bottom: 12px;
}

.result-heading {
    color: var(--navy);
    font-size: 1.75rem;
    font-weight: 600;
    margin: 0 0 8px;
}

.result-placeholder p {
    max-width: 34ch;
    line-height: 1.7;
    font-size: .95rem;
    margin: 0;
}

/* =========================================
   CLASSIFICATION
========================================= */

.result-badge {
    display: flex;
    align-items: center;
    gap: 13px;

    padding: 12px 15px;
    background: #e0ebfc;
    border-radius: 22px;

    min-height: 82px;
}

.result-icon {
    width: 65px;
    height: 65px;
    flex-shrink: 0;

    border-radius: 50%;

    background: linear-gradient(
        145deg,
        #4b9bf0,
        #1e62d0
    );

    display: flex;
    align-items: center;
    justify-content: center;
}

.result-icon svg {
    width: 39px;
    height: 39px;
}

.result-name {
    color: var(--navy);
    font-size: clamp(1.2rem, 2vw, 1.9rem);
    font-weight: 700;
    line-height: 1.2;
}

.result-confidence {
    margin: 14px 0 8px;
    color: var(--text);
    font-size: 1.1rem;
}

.result-confidence strong {
    color: var(--blue);
    font-size: clamp(1.8rem, 3vw, 2.5rem);
    font-weight: 700;
}

.result-status {
    display: inline-block;
    padding: 7px 13px;
    background: #e5efff;
    color: #275da9;
    border-radius: 50px;
    font-size: .85rem;
    font-weight: 600;
    margin-bottom: 9px;
}

.result-description {
    color: #253d67;
    font-size: .92rem;
    line-height: 1.7;
    margin-top: 5px;
}

/* =========================================
   PROBABILITY TRAY
========================================= */

.probability-tray {
    background: #e1edfd;
    border-radius: 24px;

    padding: 18px 21px;
    margin-top: 17px;
}

.tray-title {
    color: var(--navy);
    font-size: 1.02rem;
    font-weight: 600;
    margin-bottom: 13px;
}

.prob-row {
    margin-bottom: 12px;
}

.prob-label {
    display: flex;
    justify-content: space-between;

    color: var(--muted);
    font-size: .85rem;

    margin-bottom: 5px;
}

.prob-label.best {
    color: var(--navy);
    font-weight: 700;
}

.prob-track {
    height: 8px;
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

/* =========================================
   SHIELD TRAY
========================================= */

.shield-tray {
    min-height: 105px;
    margin-top: 14px;

    border-radius: 23px;
    background: #e1edfd;

    display: flex;
    align-items: center;
    justify-content: center;
}

.shield-art {
    width: 225px;
    height: 115px;
}

/* =========================================
   PERFORMANCE
========================================= */

.benchmark-title {
    color: var(--navy);
    font-size: 1.5rem;
    font-weight: 700;
    margin: 25px 0 16px;
}

.metric-box {
    background: #e5efff;
    border-radius: 20px;
    padding: 17px 10px;
    text-align: center;
    height: 100%;
}

.metric-label {
    color: var(--muted);
    font-size: .84rem;
    font-weight: 500;
}

.metric-value {
    color: var(--blue);
    font-size: 1.8rem;
    font-weight: 700;
    margin-top: 5px;
}

/* =========================================
   TABS & TABLES
========================================= */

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

/* =========================================
   DISCLAIMER & FOOTER
========================================= */

.disclaimer {
    background: #fff5dc;
    color: #82611e;
    border-radius: 16px;
    padding: 13px 17px;
    font-size: .87rem;
    line-height: 1.7;
    margin-top: 22px;
}

.footer {
    text-align: center;
    color: var(--muted);
    font-size: .84rem;
    padding: 23px 0 5px;
    line-height: 1.8;
}

/* =========================================
   WAVES
========================================= */

.bottom-waves {
    width: 100%;
    height: 110px;
    margin-top: 20px;
    pointer-events: none;
}

/* =========================================
   RESPONSIVE
========================================= */

@media(max-width: 1050px) {

    .hero {
        min-height: 150px;
    }

    .brand-icon {
        width: 75px;
        height: 85px;
    }

    .hero-brain {
        width: 110px;
    }

    .tagline {
        font-size: .95rem;
    }
}

@media(max-width: 760px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        width: calc(100% + 2rem);
        margin-left: -1rem;
        margin-right: -1rem;
        min-height: 125px;
        padding: 15px 4%;
    }

    .brand {
        gap: 8px;
    }

    .brand-icon {
        width: 55px;
        height: 65px;
    }

    .brand-title {
        font-size: 1.7rem;
    }

    .brand-subtitle {
        font-size: .7rem;
    }

    .hero-brain {
        width: 70px;
        height: 90px;
    }

    .tagline {
        display: none;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        padding: 14px !important;
        border-radius: 26px !important;
    }

    .upload-frame {
        min-height: 320px;
    }

    .result-placeholder {
        min-height: 240px;
    }
}

@media(max-width: 480px) {

    .brand-icon {
        width: 45px;
        height: 55px;
    }

    .brand-title {
        font-size: 1.45rem;
    }

    .hero-brain {
        width: 55px;
    }

    .upload-heading {
        font-size: 1.4rem;
    }

    .result-name {
        font-size: 1.2rem;
    }

    .result-confidence strong {
        font-size: 1.8rem;
    }

    .metric-value {
        font-size: 1.35rem;
    }
}

</style>
""")


# =========================================================
# 6. SVG ILLUSTRATIONS
# =========================================================

BRAIN_SVG = """
<svg viewBox="0 0 120 130" width="100%" height="100%"
     xmlns="http://www.w3.org/2000/svg">

<defs>
    <linearGradient id="brainFill" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#ffffff"/>
        <stop offset="45%" stop-color="#edf6ff"/>
        <stop offset="100%" stop-color="#a9cef5"/>
    </linearGradient>

    <linearGradient id="brainStroke" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#75b5f5"/>
        <stop offset="100%" stop-color="#225bb8"/>
    </linearGradient>

    <filter id="brainShadow" x="-30%" y="-30%" width="160%" height="160%">
        <feGaussianBlur stdDeviation="3"/>
    </filter>
</defs>

<ellipse cx="60" cy="116" rx="35" ry="6"
         fill="#6d9edc" opacity=".18" filter="url(#brainShadow)"/>

<path d="
M59 19
C48 7 31 12 27 25
C13 25 9 39 16 49
C6 60 12 76 23 80
C18 94 30 104 42 99
C47 111 57 110 60 102
C63 110 76 111 81 99
C94 105 106 93 97 80
C109 72 109 56 99 49
C105 36 96 23 83 25
C77 12 67 12 59 19Z"
fill="url(#brainFill)"
stroke="url(#brainStroke)"
stroke-width="3.5"
stroke-linejoin="round"/>

<path d="
M60 19V102
M29 29C22 35 26 45 35 46
M20 55C31 51 40 58 38 68
M24 79C34 73 43 81 43 91
M44 19C50 27 48 35 43 39
M45 46C53 43 57 49 56 57
M38 63C49 61 53 70 48 78
M91 29C98 36 94 45 85 46
M100 55C89 51 80 58 82 68
M96 79C86 73 77 81 77 91
M76 19C70 27 72 35 77 39
M75 46C67 43 63 49 64 57
M82 63C71 61 67 70 72 78"
fill="none"
stroke="#80b1e9"
stroke-width="2.2"
stroke-linecap="round"/>

<path d="M35 29C40 20 49 20 54 25"
fill="none" stroke="#fff" stroke-width="4"
stroke-linecap="round" opacity=".9"/>

<path d="M72 23C78 18 85 21 88 26"
fill="none" stroke="#fff" stroke-width="3"
stroke-linecap="round" opacity=".8"/>

</svg>
"""


UPLOAD_SVG = """
<svg class="upload-art" viewBox="0 0 205 175"
     xmlns="http://www.w3.org/2000/svg">

<defs>
    <linearGradient id="uploadBlue" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#4b9bf0"/>
        <stop offset="100%" stop-color="#1f55bc"/>
    </linearGradient>
    <linearGradient id="uploadWhite" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#fff"/>
        <stop offset="100%" stop-color="#c8e0ff"/>
    </linearGradient>
</defs>

<!-- Scanner corners -->
<path d="M35 32V14H55 M150 14H170V32
         M35 135V153H55 M150 153H170V135"
      fill="none" stroke="#3275d8" stroke-width="5"
      stroke-linecap="round" stroke-linejoin="round"/>

<!-- Brain -->
<g transform="translate(48 16) scale(.91)">
    <path d="
    M59 19C48 7 31 12 27 25
    C13 25 9 39 16 49
    C6 60 12 76 23 80
    C18 94 30 104 42 99
    C47 111 57 110 60 102
    C63 110 76 111 81 99
    C94 105 106 93 97 80
    C109 72 109 56 99 49
    C105 36 96 23 83 25
    C77 12 67 12 59 19Z"
    fill="url(#uploadWhite)"
    stroke="#5d9de4"
    stroke-width="3.5"/>

    <path d="M60 19V102
    M29 29C22 35 26 45 35 46
    M20 55C31 51 40 58 38 68
    M24 79C34 73 43 81 43 91
    M44 19C50 27 48 35 43 39
    M91 29C98 36 94 45 85 46
    M100 55C89 51 80 58 82 68
    M96 79C86 73 77 81 77 91
    M76 19C70 27 72 35 77 39"
    fill="none" stroke="#82b5eb"
    stroke-width="2.2" stroke-linecap="round"/>
</g>

<!-- Camera circle -->
<circle cx="148" cy="125" r="28"
        fill="url(#uploadBlue)"
        stroke="#edf5ff" stroke-width="3"/>

<g transform="translate(132 109)"
   fill="none" stroke="#fff"
   stroke-width="2.4"
   stroke-linejoin="round">

    <path d="M3 8H8L11 4H20L23 8H28V26H3Z"/>
    <circle cx="15.5" cy="17" r="5.5"/>
</g>

<!-- Sparkles -->
<path d="M179 47L183 57L193 61L183 65L179 75L175 65L165 61L175 57Z"
      fill="#78b6f2"/>

<path d="M25 85L28 92L35 95L28 98L25 105L22 98L15 95L22 92Z"
      fill="#91bff0"/>

</svg>
"""


SHIELD_SVG = """
<svg class="shield-art" viewBox="0 0 225 115"
     xmlns="http://www.w3.org/2000/svg">

<defs>
    <linearGradient id="shieldBrain" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#fff"/>
        <stop offset="100%" stop-color="#b7d7fa"/>
    </linearGradient>

    <linearGradient id="shieldBlue" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#59a8f5"/>
        <stop offset="100%" stop-color="#174db6"/>
    </linearGradient>
</defs>

<ellipse cx="110" cy="102" rx="77" ry="8"
         fill="#fff" opacity=".45"/>

<!-- Brain -->
<g transform="translate(57 5) scale(.85)">
    <path d="
    M59 19C48 7 31 12 27 25
    C13 25 9 39 16 49
    C6 60 12 76 23 80
    C18 94 30 104 42 99
    C47 111 57 110 60 102
    C63 110 76 111 81 99
    C94 105 106 93 97 80
    C109 72 109 56 99 49
    C105 36 96 23 83 25
    C77 12 67 12 59 19Z"
    fill="url(#shieldBrain)"
    stroke="#6da7e7"
    stroke-width="3"/>

    <path d="M60 19V102
    M29 29C22 35 26 45 35 46
    M20 55C31 51 40 58 38 68
    M91 29C98 36 94 45 85 46
    M100 55C89 51 80 58 82 68"
    fill="none"
    stroke="#80b2e8"
    stroke-width="2.2"
    stroke-linecap="round"/>
</g>

<!-- Shield -->
<g transform="translate(146 56)">
    <path d="
    M0 -34
    L29 -23
    V4
    C29 22 14 34 0 40
    C-14 34 -29 22 -29 4
    V-23Z"
    fill="url(#shieldBlue)"
    stroke="#fff"
    stroke-width="3"/>

    <path d="M-14 1L-4 12L15 -10"
          fill="none"
          stroke="#fff"
          stroke-width="6"
          stroke-linecap="round"
          stroke-linejoin="round"/>
</g>

<!-- Sparkles -->
<path d="M30 20L34 29L43 33L34 37L30 46L26 37L17 33L26 29Z"
      fill="#7eb7ef"/>

<path d="M205 27L208 34L215 37L208 40L205 47L202 40L195 37L202 34Z"
      fill="#8ebcf0"/>

</svg>
"""


SPARKLE_SVG = """
<svg viewBox="0 0 40 40" width="28" height="28"
     xmlns="http://www.w3.org/2000/svg">
    <path d="M20 1L25 15L39 20L25 25L20 39L15 25L1 20L15 15Z"
          fill="#3275d8"/>
</svg>
"""


# =========================================================
# 7. MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Downloading & loading fine-tuned ResNet50 model...")
def load_resnet_model():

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
            "Please verify that sharing is set to Anyone with the link."
        )

    model = tf.keras.models.load_model(
        MODEL_LOCAL_PATH,
        compile=False
    )

    return model


# =========================================================
# 8. IMAGE PREPROCESSING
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
# 9. HTML COMPONENTS
# =========================================================

def render_probability_bars(probs):

    sorted_probs = sorted(
        zip(CLASS_NAMES, probs),
        key=lambda item: item[1],
        reverse=True
    )

    bars_html = ""

    for index, (class_name, probability) in enumerate(sorted_probs):

        percentage = float(probability) * 100

        best_class = "best" if index == 0 else ""

        bars_html += f"""
        <div class="prob-row">

            <div class="prob-label {best_class}">
                <span>{html.escape(class_name)}</span>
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
            {SPARKLE_SVG}
            Class Probability Distribution
        </div>

        {bars_html}

    </div>
    """


def render_result_card(pred_class, pred_conf):

    info = CLASS_INFO[pred_class]

    if pred_class == "notumor":
        icon_svg = """
        <svg viewBox="0 0 50 50" fill="none"
             xmlns="http://www.w3.org/2000/svg">
            <path d="M25 3L43 10V23C43 35 35 43 25 47C15 43 7 35 7 23V10Z"
                  fill="#fff"/>
            <path d="M15 25L22 32L36 17"
                  stroke="#3275d8" stroke-width="4"
                  stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        """
    else:
        icon_svg = BRAIN_SVG.replace(
            'width="100%" height="100%"',
            'width="39" height="39"'
        )

    return f"""
    <div class="result-badge">

        <div class="result-icon">
            {icon_svg}
        </div>

        <div class="result-name">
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
    """


def render_metric(label, value):

    st.html(f"""
    <div class="metric-box">

        <div class="metric-label">
            {html.escape(label)}
        </div>

        <div class="metric-value">
            {html.escape(value)}
        </div>

    </div>
    """)


# =========================================================
# 10. HEADER
# =========================================================

st.html(f"""
<div class="hero">

    <div class="brand">

        <div class="brand-icon">
            {BRAIN_SVG}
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

        <div class="hero-brain">
            {BRAIN_SVG}
        </div>

    </div>

</div>
""")


# =========================================================
# 11. INTRODUCTION
# =========================================================

st.html("""
<div class="intro">

    Upload a brain MRI scan for AI-powered classification
    using our fine-tuned <strong>ResNet50</strong> model.

    The system classifies scans into four categories:
    <strong>Glioma, Meningioma, Pituitary Tumor,</strong>
    and <strong>No Tumor.</strong>

</div>
""")


# =========================================================
# 12. LOAD MODEL
# =========================================================

try:

    model = load_resnet_model()

except Exception as exc:

    st.error(f"Error loading model: {exc}")
    st.stop()


# =========================================================
# 13. UPLOAD & RESULT LAYOUT
# =========================================================

col_upload, col_result = st.columns(
    [0.96, 1.08],
    gap="small"
)


# ---------------------------------------------------------
# UPLOAD CARD
# ---------------------------------------------------------

with col_upload:

    with st.container(border=True):

        st.html("""
        <div class="section-title">
            ✦ Upload MRI Scan
        </div>
        """)

        st.html(f"""
        <div class="upload-frame">

            {UPLOAD_SVG}

            <h2 class="upload-heading">
                Upload a Brain MRI
            </h2>

            <p class="upload-description">
                Select a clear brain MRI image
                for AI analysis and classification.
            </p>

        </div>
        """)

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

            st.html("""
            <div class="upload-caption">
                JPG • JPEG • PNG
                <br>
                Maximum clarity is recommended
            </div>
            """)


# ---------------------------------------------------------
# RESULT CARD
# ---------------------------------------------------------

with col_result:

    with st.container(border=True):

        st.html("""
        <div class="section-title">
            ✦ Analysis Result
        </div>
        """)

        if uploaded_file is None:

            st.html(f"""
            <div class="result-placeholder">

                <div class="placeholder-art">
                    {BRAIN_SVG}
                </div>

                <h2 class="result-heading">
                    Awaiting MRI Scan
                </h2>

                <p>
                    Upload a brain MRI image to see
                    the classification results here.
                </p>

            </div>

            <div class="shield-tray">
                {SHIELD_SVG}
            </div>
            """)

        else:

            processed_input = prepare_image(pil_img)

            with st.spinner("Analyzing MRI scan..."):

                probs = model.predict(
                    processed_input,
                    verbose=0
                )[0]

            pred_idx = int(np.argmax(probs))

            pred_class = CLASS_NAMES[pred_idx]

            pred_conf = float(probs[pred_idx]) * 100

            info = CLASS_INFO[pred_class]

            # Result layout
            result_image_col, result_info_col = st.columns(
                [1, 1],
                gap="medium"
            )

            with result_image_col:

                st.image(
                    pil_img,
                    use_container_width=True
                )

                st.caption("Analyzed MRI Scan")

            with result_info_col:

                st.html(
                    render_result_card(
                        pred_class,
                        pred_conf
                    )
                )

            # Probability distribution
            st.html(
                render_probability_bars(probs)
            )

            # Shield illustration
            st.html(f"""
            <div class="shield-tray">
                {SHIELD_SVG}
            </div>
            """)


# =========================================================
# 14. MODEL PERFORMANCE
# =========================================================

st.html("""
<div class="benchmark-title">
    ✦ Model Performance
</div>
""")

metric1, metric2, metric3 = st.columns(3, gap="medium")

with metric1:
    render_metric("Test Accuracy", "95.90%")

with metric2:
    render_metric("Macro F1-Score", "0.9579")

with metric3:
    render_metric("Test Loss", "0.3566")


# =========================================================
# 15. BENCHMARK & PER-CLASS METRICS
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2 = st.tabs([
    "🏆 Model Benchmark Overview",
    "📈 ResNet50 Per-Class Metrics"
])


with tab1:

    st.markdown("### Architecture Comparison")

    st.caption(
        "Comparison of the evaluated deep learning "
        "architectures on the test dataset."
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

    st.markdown("### ResNet50 Classification Metrics")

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
# 16. DISCLAIMER
# =========================================================

st.html("""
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

<div class="bottom-waves">

    <svg viewBox="0 0 1440 110"
         preserveAspectRatio="none"
         width="100%" height="100%">

        <path
            d="M0 45 C180 0 300 95 530 70
               S930 5 1150 48 S1350 75 1440 35
               V110 H0Z"
            fill="#c9ddf9"
            opacity=".55"/>

        <path
            d="M0 75 C200 25 370 110 620 85
               S1050 25 1260 70 S1380 90 1440 65
               V110 H0Z"
            fill="#b5d0f7"
            opacity=".6"/>

    </svg>

</div>
""")
