# System Architecture & Data Flow Documentation

## 1. Architectural Principles
PlantCare AI is engineered around four core software and ML architecture principles:
1. **Strict Modularity:** Dataset auditing (`src/data_loader.py`), preprocessing (`src/preprocessing.py`), model construction (`src/cnn_model.py`, `src/efficientnet_model.py`), training (`src/train.py`), evaluation (`src/evaluate.py`), inference (`src/predict.py`), Grad-CAM (`src/gradcam.py`), agricultural knowledge (`src/disease_info.py`), and UI (`app.py`) are cleanly separated.
2. **Single Source of Truth (`config/config.py`):** Input dimensions (`224x224x3`), split ratios (`70/15/15`), random seed (`42`), and OOD thresholds are centrally declared.
3. **Zero Train/Serve Skew:** Both `tf.data` training pipelines and Streamlit PIL inference output bilinearly resized `float32` RGB tensors in `[0.0, 255.0]`. Normalization occurs *inside* each saved Keras model (`Rescaling(1/255)` in Custom CNN; built-in rescaling in EfficientNetB0).
4. **Decoupled Offline Training vs. Online Inference:** The Streamlit app loads pre-saved `.keras` artifacts via `@st.cache_resource` and never triggers model training during user interaction.

## 2. System Architecture Diagram
![System Architecture](../diagrams/system_architecture.png)

### Offline Training Pipeline
`PlantVillage raw/color` -> `PIL Verify + SHA-256 Deduplication` -> `Stratified 70/15/15 Split` -> `tf.data + Training-Only Augmentation` -> `Custom CNN & 2-Stage EfficientNetB0 Training` -> `Best .keras Checkpoints` -> `Untouched Test Set Evaluation -> results/`.

### Online Inference Pipeline
`User` -> `Streamlit UI` -> `File Extension / Size / PIL Integrity / Resolution / EXIF Validation` -> `224x224 float32 Preprocessing` -> `Loaded .keras Model` -> `Top-3 Softmax + Entropy/Margin/Foliage OOD Checks` + `Grad-CAM (top_conv)` + `Disease Knowledge Base Lookup` -> `Structured Output & Disclaimer -> User`.

## 3. Data Flow Diagrams (Level 0 & Level 1)
![Data Flow Diagram](../diagrams/data_flow_diagram.png)

### Data Stores
- **D1 (`models/`):** Saved `.keras` model weights and `class_names.json`.
- **D2 (`src/disease_info.py`):** 38-class structured symptoms, general management practices, references, and mandatory disclaimer.
- **D3 (`results/`):** Real held-out test metrics, classification reports, training curves, and confusion matrices.

## 4. Model Comparison Architecture
![Model Architecture](../diagrams/model_architecture.png)
