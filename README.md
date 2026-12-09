# PlantCare AI: An Intelligent Plant Disease Detection and Classification System Using Deep Learning and Transfer Learning

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18--2.22-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 1. Project Overview
**PlantCare AI** is a modular, reproducible, and explainable deep learning web application that classifies plant leaf images into healthy or diseased categories across 14 crop species (38 PlantVillage classes). Built to meet B.Tech CSE (AI & ML) and technical internship assessment standards, the repository compares a **Custom 4-Block Convolutional Neural Network (CNN)** trained from scratch against an **EfficientNetB0** transfer-learning model with two-stage fine-tuning, and integrates **Grad-CAM** visual explanations directly into a multi-page **Streamlit** interface.

## 2. Problem Statement
Crop foliar diseases cause significant agricultural yield and quality losses when detected late. Manual diagnosis relies on trained agronomists who are rarely immediately accessible in rural areas. Standard "black-box" image classifiers also pose risks: they can silently fail on corrupted uploads, unsupported crops, or non-leaf images while displaying overconfident probabilities.

## 3. Project Objectives
- Build a clean, leakage-free data ingestion pipeline with image integrity checks, SHA-256 deduplication, and stratified 70/15/15 train/validation/test splits.
- Develop and experimentally compare a **Custom CNN baseline** against **EfficientNetB0 Transfer Learning** on the exact same held-out test set.
- Evaluate both models using Accuracy, Weighted & Macro Precision/Recall/F1-score, Confusion Matrices, and Training/Validation curves.
- Integrate **Grad-CAM** so users can visually verify which leaf regions drove the model's decision.
- Deploy a non-retraining **Streamlit** web application with robust input validation, Top-3 predictions, uncertainty/OOD heuristic warnings, symptom & management guidance, and clear non-diagnostic disclaimers.
- Provide automated `pytest` unit tests, Jupyter notebooks, architecture/DFD diagrams, and comprehensive viva documentation.

## 4. Proposed Solution
PlantCare AI separates offline model experimentation (`src/data_loader.py`, `src/train.py`, `src/evaluate.py`) from online inference (`src/predict.py`, `src/gradcam.py`, `app.py`) while sharing a single preprocessing contract (`config/config.py`, `src/preprocessing.py`) to eliminate train/serve skew. Both models accept `float32` RGB `(224, 224, 3)` tensors in `[0.0, 255.0]` and handle pixel normalization internally.

## 5. Dataset Details & Source
- **Dataset:** PlantVillage Dataset (Mohanty, Hughes, & Salathe, 2016, *Frontiers in Plant Science*)
- **Official Repository:** https://github.com/spMohanty/PlantVillage-Dataset
- **License / Usage Terms:** CC0 1.0 Universal (Public Domain Dedication)
- **Scope:** 54,305+ RGB leaf images (`raw/color/`) spanning **14 crop species** (Apple, Blueberry, Cherry, Corn/Maize, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato) and **38 classes** (26 diseased, 12 healthy).
- See [`data/dataset_instructions.md`](data/dataset_instructions.md) for download steps and hardware-friendly CPU subsetting.

## 6. Technologies Used
| Component | Technology |
| :--- | :--- |
| Programming Language | Python 3.11 / 3.12 |
| Deep Learning | TensorFlow / Keras (2.18–2.22, Keras 3 compatible) |
| Primary Model | EfficientNetB0 (ImageNet Pretrained Transfer Learning + Fine-Tuning) |
| Baseline Model | Custom 4-Block CNN (Built from Scratch) |
| Image Processing | OpenCV, Pillow |
| Numerical & Tabular | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Explainable AI | Gradient-weighted Class Activation Mapping (Grad-CAM) |
| Web Interface | Streamlit |
| Model Evaluation | Scikit-learn |
| Testing & Tooling | Pytest, VS Code, Jupyter Notebook, Git & GitHub |

## 7. System Architecture
![System Architecture](diagrams/system_architecture.png)

Detailed architectural explanation is available in [`docs/architecture.md`](docs/architecture.md).

## 8. Data Flow Diagram (Level 0 & Level 1)
![Data Flow Diagram](diagrams/data_flow_diagram.png)

## 9. Model Architecture & Training Methodology
![Model Architecture](diagrams/model_architecture.png)

- **Model 1 — Custom CNN (`src/cnn_model.py`):** 4 convolutional blocks (`32 -> 64 -> 128 -> 256` filters, `3x3`, BatchNorm, ReLU, MaxPooling2D), `GlobalAveragePooling2D`, `Dropout(0.40)`, `Dense(256)` + BN + ReLU + `Dropout(0.30)`, and `Softmax`.
- **Model 2 — EfficientNetB0 (`src/efficientnet_model.py`):** Flat Functional wiring directly onto `base_model.output` (exposing `top_conv` directly for Keras 3 Grad-CAM).
  - *Stage 1 (Feature Extraction):* Freeze entire ImageNet backbone; train custom head with `Adam(lr=1e-3)`.
  - *Stage 2 (Fine-Tuning):* Unfreeze top 20–30 backbone layers while keeping all `BatchNormalization` layers frozen; recompile with `Adam(lr=1e-5)`.
- **Safeguards:** Reproducible seed (`42`), training-only augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`), balanced `class_weight`, `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.

## 10. Model Evaluation
Run `python -m src.evaluate` after training to compute genuine held-out test metrics (never fabricated or assumed in advance):

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (Baseline) | *Run `src.evaluate`* | *Run `src.evaluate`* | *Run `src.evaluate`* | *Run `src.evaluate`* | *Run `src.evaluate`* |
| EfficientNetB0 (Transfer Learning) | *Run `src.evaluate`* | *Run `src.evaluate`* | *Run `src.evaluate`* | *Run `src.evaluate`* | *Run `src.evaluate`* |

All real metrics and plots are saved to `results/evaluation/` and `results/plots/` and loaded dynamically into the Streamlit **Model Performance** page.

## 11. Use Cases & Practical Applications
- Preliminary leaf disease screening and healthy/diseased triage
- Explainable visual inspection via Grad-CAM heatmaps
- Agricultural student education and symptom reference lookup
- Reproducible deep learning benchmark comparing from-scratch CNN vs. transfer learning
- See [`docs/use_cases.md`](docs/use_cases.md) for all 10 documented use cases with actors, preconditions, steps, and expected outcomes.

## 12. Installation & Local Execution (Windows + VS Code)

### Step 1: Clone & Create Virtual Environment (PowerShell)
```powershell
git clone <your-github-repo-url>
cd PlantCare-AI
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(Python 3.11 or 3.12 is recommended on Windows for full TensorFlow 2.22 + Streamlit 1.68 compatibility.)*

### Step 2: Download & Prepare PlantVillage Dataset
Follow [`data/dataset_instructions.md`](data/dataset_instructions.md) so the 38 class folders sit inside `data/raw/color/`.

### Step 3: Train Both Models
```powershell
# Option A: CPU-only Windows laptop (balanced subset: up to 150 images/class)
python -m src.train --model both --cpu-fast

# Option B: Full dataset (recommended with NVIDIA GPU or Google Colab)
python -m src.train --model both
```

### Step 4: Evaluate on the Held-Out Test Split
```powershell
python -m src.evaluate
```

### Step 5: Run Automated Unit Tests
```powershell
pytest -v
```

### Step 6: Launch the Streamlit Web Application
```powershell
streamlit run app.py
```

## 13. Screenshots
Place captured screenshots of your live local Streamlit session inside `screenshots/` (see [`screenshots/README.md`](screenshots/README.md) for the recommended checklist).

## 14. Project Limitations & Future Improvements
- **Lab-to-Field Domain Shift:** PlantVillage uses detached leaves on plain lab backgrounds; cluttered field images can degrade accuracy.
- **Closed-World Softmax Limit:** Models only know the 38 PlantVillage classes. Heuristic entropy + foliage-color OOD checks provide warnings, not guarantees.
- **Not a Certified Diagnosis:** Outputs are educational screening estimates only.
- **Future Work:** Fine-tuning on real in-field datasets (e.g., PlantDoc), energy-based OOD detection, multi-label co-infection detection, temperature scaling calibration, and TFLite mobile edge deployment.
- Full discussion: [`docs/limitations.md`](docs/limitations.md).

## 15. Documentation & Internship Submission Package
- Technical Project Report: [`docs/project_report.md`](docs/project_report.md)
- System Architecture & DFD Details: [`docs/architecture.md`](docs/architecture.md)
- Use Cases: [`docs/use_cases.md`](docs/use_cases.md)
- System Limitations & Responsible AI: [`docs/limitations.md`](docs/limitations.md)
- 42 Technical Viva Q&As: [`docs/viva_questions.md`](docs/viva_questions.md)

## 16. References
1. Mohanty, S. P., Hughes, D. P., & Salathe, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection*. Frontiers in Plant Science, 7:1419.
2. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019.
3. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017.
4. Agricultural extension references: Cornell Cooperative Extension, UF/IFAS Extension, UC IPM, Penn State Extension, USDA ARS / USAblight.

## 17. Author Information
- **Program:** B.Tech Computer Science (Artificial Intelligence & Machine Learning)
- **License:** MIT License (see [`LICENSE`](LICENSE))
