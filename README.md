# 🧠 Brain Tumor MRI Multi-Class Classification

A deep learning-based computer vision project for classifying brain MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**.

The final deployed model (**ResNet50**) was selected after data quality auditing, strict MD5 deduplication, leakage-free splitting, and benchmarking a scratch-built **Custom CNN** alongside transfer learning backbones (**ResNet50**, **DenseNet121**, and **EfficientNetB0**).

---

## 🚀 Project Links

| Resource | Link |
| :--- | :--- |
| 📓 Kaggle Notebook | [View Notebook](https://www.kaggle.com/code/samoura/brain-tumor-mri-multi-class-classification) |
| 🌐 Live Demo | [Try the App](https://brain-tumor-mri-multi-class-classification.streamlit.app/) |
| 📦 Trained Model (`ResNet50_best.keras`) | [Google Drive Link](https://drive.google.com/file/d/1YGD7e-MkYiSZbwtVMMOTzIXa4FyZqcrq/view?usp=sharing) |

---

## 📋 Project Overview

Brain tumors require accurate and timely radiological screening across distinct anatomical and pathological presentations.

This project builds an end-to-end brain MRI classification pipeline:

**Data Auditing & MD5 Deduplication → Stratified Splitting → Conservative Augmentation → Multi-Model Benchmarking → Fine-Tuned ResNet50 → Streamlit Deployment**

---

## 📊 Dataset & Data Integrity

The project uses the **Brain Tumor MRI Dataset** (`masoudnickparvar/brain-tumor-mri-dataset`) downloaded via `kagglehub`, containing `5,600` training images and `1,600` test images balanced across four classes:

| Class | Meaning |
| :--- | :--- |
| `glioma` | Glioma tumor MRI scan |
| `meningioma` | Meningioma tumor MRI scan |
| `notumor` | Normal brain MRI scan (no tumor) |
| `pituitary` | Pituitary tumor MRI scan |

### Cleaning & Leakage Prevention

* **Integrity & Quality Checks:** Verified `0` corrupted images and `0` blank/low-contrast (`contrast < 5`) scans across both splits, while profiling color modes (`RGB`, `L`, `RGBA`, `P`), image dimensions, aspect ratios, brightness, contrast, and Laplacian blur scores.
* **MD5 Hash Deduplication:** Removed duplicate scans (`309` duplicate rows / `138` unique images in training; `31` duplicate rows / `15` unique images in testing) with zero cross-class conflicts and **`0` train-test hash overlap**.
* **Stratified Split (`random_state = 42`):**
  - **Training Set:** `4,886` images (`90%` of cleaned training set with conservative augmentation)
  - **Validation Set:** `543` images (`10%` of cleaned training set)
  - **Testing Set:** `1,584` held-out unseen images

---

## ⚙️ Preprocessing & Training Setup

- **Image Standardization:** Resized to `224 × 224` RGB (`IMG_SIZE = (224, 224)`).
- **Data Augmentation (Train Only):** Mild `rotation_range=15`, `width_shift_range=0.1`, `height_shift_range=0.1`, `zoom_range=0.15`, `brightness_range=[0.9, 1.1]`, and `fill_mode="nearest"`, while validation and test sets remain unaugmented.
- **Training & Callbacks:** Trained with `mixed_float16` precision, `categorical_crossentropy` loss, `Adam` optimizer, and `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` callbacks.

---

## 🧠 Benchmarked Models & Architecture

Four models were trained and evaluated in the notebook:

1. **Custom CNN (Scratch Baseline):** `4,276,740` parameters (`Conv2D` + `BatchNormalization` + `MaxPooling2D` + `GlobalAveragePooling2D` + `Dense(256, L2=1e-4)` + `Dropout(0.3)`).
2. **ResNet50 (Final Selected Model):** Pretrained ImageNet backbone (`24,114,308` total parameters / `16,622,852` trainable parameters after freezing the first `130` layers) with `ResNet50` `preprocess_input`, `Dense(256, ReLU, L2=1e-4)`, `BatchNormalization`, `Dropout(0.4)`, and `Dense(4, Softmax)`.
3. **DenseNet121:** Pretrained transfer learning benchmark evaluated on the same split.
4. **EfficientNetB0:** Pretrained transfer learning benchmark evaluated on the same split.

---

## 📈 Model Performance & Benchmark

### 🏆 Multi-Model Comparison (`1,584` Test Images)

| Model | Test Accuracy | Test Loss | Macro F1 | Total Parameters |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet50 (Selected)** | **95.90%** | `0.3566` | **0.9579** | `24,114,308` |
| **EfficientNetB0** | `95.33%` | **`0.3429`** | `0.9520` | `~5.3M` |
| **DenseNet121** | `94.89%` | `0.4011` | `0.9479` | `~8.0M` |
| **Custom CNN (Baseline)** | `81.44%` | `0.7775` | `0.8051` | `4,276,740` |

### ResNet50 Summary Metrics

```text
Test Accuracy   : 95.90% (0.9590)
Test Loss       : 0.3566
Macro Precision : 0.9611
Macro Recall    : 0.9581
Macro F1-Score  : 0.9579
Weighted F1     : 0.9582
```

### Per-Class Classification Report (ResNet50)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `glioma` | `0.9970` | `0.8575` | `0.9220` | `386` |
| `meningioma` | `0.9282` | `0.9749` | `0.9510` | `398` |
| `notumor` | `0.9412` | `1.0000` | `0.9697` | `400` |
| `pituitary` | `0.9780` | `1.0000` | `0.9889` | `400` |

---

## 🌐 Deployment

The fine-tuned **ResNet50** model is deployed as an interactive web application using **Streamlit**, downloading `ResNet50_best.keras` from Google Drive and caching it with `@st.cache_resource`.

The application allows users to:
1. Upload a brain MRI image (`JPG`, `JPEG`, or `PNG`).
2. Preprocess the scan to `224 × 224` RGB using `ResNet50` preprocessing.
3. View the predicted class, confidence score, and probability distribution across all four categories.

---

## 📁 Repository Structure

```text
Brain-Tumor-MRI-Multi-Class-Classification/
│
├── app.py
├── requirements.txt
└── README.md
```

| File | Description |
| :--- | :--- |
| `app.py` | Streamlit application for MRI upload, preprocessing, and ResNet50 inference |
| `requirements.txt` | Python dependencies required to run the app |
| `README.md` | Project documentation, methodology, benchmark results, and setup guide |

---

## 🛠️ Technologies & Libraries Used

- **Environment & Data:** Kaggle Notebooks, GPU Acceleration, `kagglehub`, `pandas`, `numpy`, `pathlib`
- **Image Auditing & Deduplication:** Pillow (`PIL`), OpenCV (`cv2`), `hashlib` (MD5)
- **Deep Learning:** TensorFlow / Keras, `ImageDataGenerator`, `mixed_float16`, `ResNet50`, `DenseNet121`, `EfficientNetB0`
- **Evaluation & Visualization:** `scikit-learn` (`classification_report`, `confusion_matrix`, `roc_curve`, `precision_recall_curve`), `matplotlib`, `seaborn`
- **Web App:** Streamlit, `gdown`

---

## ▶️ Run Locally

Clone the repository and install the dependencies:

```bash
git clone [https://github.com/Samira-Hassann/Brain-Tumor-MRI-Multi-Class-Classification.git](https://github.com/Samira-Hassann/Brain-Tumor-MRI-Multi-Class-Classification.git)
cd Brain-Tumor-MRI-Multi-Class-Classification
pip install -r requirements.txt
```

Then run:

```bash
streamlit run app.py
```

---

## ⚠️ Disclaimer

This project is built for educational and research purposes only and should not be used as a standalone medical diagnostic tool.

---

## 👩‍💻 Author

**Samira Hassan**  
Junior ML Engineer & Data Scientist  
Interested in Machine Learning, Deep Learning, Computer Vision, and NLP.
