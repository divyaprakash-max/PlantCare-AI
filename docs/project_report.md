# Technical Project Report — PlantCare AI

**Title:** PlantCare AI: An Intelligent Plant Disease Detection and Classification System Using Deep Learning and Transfer Learning  
**Domain:** Computer Vision, Deep Learning, Transfer Learning, Explainable AI (XAI)  
**Target Standard:** B.Tech CSE (AI & ML) / Technical Internship Review Package

---

## 1. Executive Summary & Project Purpose
Agricultural productivity faces persistent threats from fungal, bacterial, viral, and pest-induced foliar diseases. Early recognition reduces preventable crop losses and unnecessary broad-spectrum chemical applications. **PlantCare AI** provides an end-to-end, reproducible, explainable screening pipeline built in Python and TensorFlow/Keras that classifies leaf images across 14 crops and 38 PlantVillage classes, compares a from-scratch Custom CNN against fine-tuned EfficientNetB0, and explains predictions using Grad-CAM inside an interactive Streamlit application.

## 2. Dataset Selection, Auditing & Splitting Strategy
- **Source:** PlantVillage Dataset (`raw/color/`), CC0 1.0 Public Domain (`https://github.com/spMohanty/PlantVillage-Dataset`).
- **Cleaning (`src/data_loader.py`):** Every image is verified with `PIL.Image.verify()` to drop corrupted files, then hashed with SHA-256 to remove exact duplicates *prior* to splitting.
- **Leakage-Free Stratified Split:** Using `random_state=42`, unique valid images are split into **70% Training**, **15% Validation**, and **15% Held-Out Test** manifests with automated disjoint-hash assertions.
- **Hardware Scalability:** A `--cpu-fast` flag caps each class at 150 unique images while maintaining 38-class balance for Windows laptops without NVIDIA GPUs.

## 3. Model Architectures & Training Methodology
### Model 1: Custom CNN Baseline (`src/cnn_model.py`)
A 4-block convolutional network (`32 -> 64 -> 128 -> 256` filters, `3x3` kernels, `BatchNormalization`, `ReLU`, `MaxPooling2D`) with an internal `Rescaling(1/255)` layer, `GlobalAveragePooling2D`, `Dropout(0.40)`, `Dense(256)` + BN + ReLU + `Dropout(0.30)`, and a `Softmax` output layer.

### Model 2: EfficientNetB0 Transfer Learning (`src/efficientnet_model.py`)
Loads `tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet")` and wires a regularized head (`GlobalAveragePooling2D` -> `BatchNormalization` -> `Dropout(0.35)` -> `Dense(256, relu)` -> `Dropout(0.25)` -> `Dense(num_classes, softmax)`) directly onto `base_model.output`.
- **Stage 1:** Freeze backbone; train new head with `Adam(lr=1e-3)`.
- **Stage 2:** Unfreeze top 20–30 backbone layers while keeping all `BatchNormalization` layers frozen; fine-tune with `Adam(lr=1e-5)`.

### Training Safeguards
- Training-only augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
- Inverse-frequency balanced `class_weight` to counter class imbalance.
- `ModelCheckpoint(monitor="val_loss")`, `EarlyStopping(patience=5, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=3)`.

## 4. Evaluation Methodology (`src/evaluate.py`)
Both models are evaluated identically on `data/splits/test_split.csv`. Reported metrics include Accuracy, Weighted & Macro Precision, Recall, F1-score, full Confusion Matrices, and per-class Classification Reports. Accuracy alone is insufficient due to class imbalance and the asymmetric cost of False Negatives (missed contagious diseases).

*Experimental Results Table (populate from `results/evaluation/model_comparison.json` after local execution — never fabricate results):*

| Model | Test Samples | Accuracy | Weighted F1 | Macro F1 | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom CNN | *Measured locally* | *Measured locally* | *Measured locally* | *Measured locally* | *Measured locally* |
| EfficientNetB0 | *Measured locally* | *Measured locally* | *Measured locally* | *Measured locally* | *Measured locally* |

## 5. Explainable AI via Grad-CAM (`src/gradcam.py`)
Grad-CAM computes gradients of the predicted class score with respect to the last convolutional layer (`top_conv` in EfficientNetB0; `cnn_last_conv` in Custom CNN), global-average-pools gradients into channel importance weights, applies ReLU to retain positive evidence, and overlays the normalized heatmap on the original RGB leaf. This verifies whether predictions focus on genuine disease lesions rather than background artifacts.

## 6. Reliability, Testing & Deployment (`app.py`, `tests/`)
- **Input Validation:** Rejects bad extensions, oversized files (`>15 MB`), corrupted bytes, and low-resolution images (`<64x64px`).
- **Uncertainty & OOD Warnings:** Combines confidence threshold (`<65%`), top-2 margin (`<15%`), normalized Shannon entropy (`>0.45`), and foliage-hue ratio (`<5%`) with explicit disclaimers.
- **Automated Testing:** 10 fast `pytest` unit tests across `tests/test_preprocessing.py`, `tests/test_prediction.py`, and `tests/test_gradcam.py` validate every critical contract without requiring full retraining.

## 7. Local Demonstration Checklist (Internship Review)
1. Show clean modular project layout and `.gitignore` in VS Code.
2. Execute `pytest -v` live to confirm all unit tests pass.
3. Start the web app via `streamlit run app.py`.
4. Upload a diseased leaf from the held-out test split; walk through crop, disease, confidence, Top-3, Grad-CAM lesion focus, symptoms, management, and disclaimer.
5. Upload a healthy leaf and confirm clean `Healthy` classification.
6. Upload an invalid file and a non-leaf photo to demonstrate validation and heuristic OOD safeguards.
7. Open *Model Performance* to compare real Custom CNN vs. EfficientNetB0 results and training graphs.
