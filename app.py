"""PlantCare AI - Streamlit Web Application.

Run locally from the repository root:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config.config import (
    CLASS_NAMES_PATH,
    CNN_MODEL_PATH,
    DIAGRAMS_DIR,
    EFFICIENTNET_MODEL_PATH,
    EVALUATION_DIR,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_METADATA_PATH,
    PLOTS_DIR,
)
from src.disease_info import (
    DISEASE_DATABASE,
    MEDICAL_AGRICULTURAL_DISCLAIMER,
    PLANTVILLAGE_CLASSES,
    get_disease_info,
    get_supported_crops,
)
from src.predict import ModelNotAvailableError, PlantDiseasePredictor
from src.preprocessing import ImageValidationError, validate_and_load_image

st.set_page_config(
    page_title="PlantCare AI | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading trained deep learning model...")
def load_predictor(model_path_str: str, class_names_path_str: str) -> PlantDiseasePredictor:
    return PlantDiseasePredictor(
        model_path=Path(model_path_str),
        class_names_path=Path(class_names_path_str),
    )


def _get_available_models() -> dict[str, Path]:
    available: dict[str, Path] = {}
    if EFFICIENTNET_MODEL_PATH.exists():
        available["EfficientNetB0 (Transfer Learning)"] = EFFICIENTNET_MODEL_PATH
    if CNN_MODEL_PATH.exists():
        available["Custom CNN (Baseline)"] = CNN_MODEL_PATH
    return available


def _load_json_if_exists(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def render_sidebar() -> tuple[str, Path | None]:
    st.sidebar.title("🌿 PlantCare AI")
    st.sidebar.caption("Deep Learning & Explainable AI for Leaf Disease Screening")
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Home",
            "Disease Detection",
            "Disease Information",
            "Model Performance",
            "About Project",
        ],
    )

    st.sidebar.divider()
    available_models = _get_available_models()
    selected_model_path: Path | None = None

    if available_models:
        selected_name = st.sidebar.selectbox(
            "Active Inference Model",
            options=list(available_models.keys()),
        )
        selected_model_path = available_models[selected_name]
        st.sidebar.success(f"Model ready: `{selected_model_path.name}`")
    else:
        st.sidebar.warning(
            "No trained `.keras` model found in `models/`. "
            "Run `python -m src.train --cpu-fast` to train locally."
        )

    st.sidebar.divider()
    st.sidebar.info(
        "Preliminary educational screening tool only - not a substitute for "
        "certified agricultural diagnosis."
    )
    return page, selected_model_path


def render_home_page() -> None:
    st.title("🌿 PlantCare AI")
    st.subheader(
        "An Intelligent Plant Disease Detection and Classification System Using "
        "Deep Learning and Transfer Learning"
    )

    st.markdown(
        """
        PlantCare AI helps students, researchers, and growers perform **preliminary visual
        screening** of plant leaf images using Deep Learning (**EfficientNetB0** transfer
        learning compared against a **Custom CNN** baseline) paired with **Grad-CAM**
        visual explanations.
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 1. Upload Leaf Image")
        st.write(
            "Upload a clear JPG, JPEG, or PNG leaf photo. PlantCare AI validates file format, "
            "integrity, and resolution before preprocessing."
        )
    with col2:
        st.markdown("### 2. Deep Learning Classification")
        st.write(
            "The trained model predicts crop species, disease or healthy status, "
            "confidence score, top-3 ranked alternatives, and uncertainty warnings."
        )
    with col3:
        st.markdown("### 3. Explainable AI (Grad-CAM)")
        st.write(
            "A Grad-CAM heatmap highlights the exact leaf regions (spots, blight margins, "
            "or chlorosis) that influenced the prediction."
        )

    st.divider()
    st.markdown("### Supported Crop Categories (PlantVillage Dataset)")
    active_classes = _load_json_if_exists(CLASS_NAMES_PATH) or PLANTVILLAGE_CLASSES
    crops = get_supported_crops(active_classes)

    cols = st.columns(4)
    for idx, crop in enumerate(crops):
        cols[idx % 4].markdown(f"- **{crop}**")

    st.caption(
        f"Total classes configured: {len(active_classes)} across {len(crops)} crop species. "
        "Do not expect accurate predictions for crops outside this list."
    )

    arch_img = DIAGRAMS_DIR / "system_architecture.png"
    if arch_img.exists():
        st.divider()
        st.markdown("### System Workflow Overview")
        st.image(str(arch_img), caption="PlantCare AI System Architecture", use_container_width=True)


def render_detection_page(selected_model_path: Path | None) -> None:
    st.title("🔬 Plant Leaf Disease Detection")
    st.write(
        "Upload a leaf photograph (`JPG`, `JPEG`, or `PNG`) to inspect the predicted crop, "
        "disease status, top-3 confidence scores, and Grad-CAM visual explanation."
    )

    if selected_model_path is None:
        st.error(
            "No trained model file is currently present in `models/`. "
            "Follow these steps in your VS Code terminal before running inference:"
        )
        setup_cmd = "\n".join([
            "# 1. Place PlantVillage images in data/raw/color/",
            "# 2. Train both models (use --cpu-fast on CPU-only laptops)",
            "python -m src.train --model both --cpu-fast",
            "# 3. Evaluate on the held-out test set",
            "python -m src.evaluate",
        ])
        st.code(setup_cmd, language="bash")
        return

    uploaded_file = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"],
        help="For best results, photograph a single leaf against a clean, well-lit background.",
    )

    if uploaded_file is None:
        st.info("Upload a leaf image above to begin analysis.")
        return

    try:
        pil_image = validate_and_load_image(uploaded_file, filename=uploaded_file.name)
    except ImageValidationError as exc:
        st.error(f"Image Validation Failed: {exc}")
        return

    left_col, right_col = st.columns([1, 1.3])
    with left_col:
        st.markdown("#### Uploaded Leaf Preview")
        st.image(
            pil_image,
            caption=f"{uploaded_file.name} ({pil_image.size[0]} x {pil_image.size[1]} px)",
            use_container_width=True,
        )

    run_gradcam = st.checkbox("Generate Grad-CAM Visual Explanation", value=True)

    if st.button("Run Disease Detection", type="primary"):
        try:
            predictor = load_predictor(str(selected_model_path), str(CLASS_NAMES_PATH))
            with st.spinner("Running preprocessing, model inference, and Grad-CAM..."):
                result = predictor.predict(
                    pil_image,
                    filename=uploaded_file.name,
                    top_k=3,
                    include_gradcam=run_gradcam,
                )
        except ModelNotAvailableError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Unexpected inference error: {exc}")
            return

        with right_col:
            st.markdown("#### Prediction Summary")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Crop", result.crop)
            m2.metric("Health Status", result.status)
            m3.metric("Confidence", f"{result.confidence_percent:.2f}%")

            if result.status == "Healthy":
                st.success(f"**Predicted Condition:** {result.crop} - {result.disease}")
            else:
                st.warning(f"**Predicted Condition:** {result.crop} - {result.disease}")

            for warn in result.warnings:
                st.warning(warn)

            st.markdown("#### Top-3 Predictions")
            top_df = pd.DataFrame(
                [
                    {
                        "Rank": p.rank,
                        "Crop": p.crop,
                        "Condition": p.disease,
                        "Status": "Healthy" if p.is_healthy else "Diseased",
                        "Confidence (%)": p.confidence_percent,
                    }
                    for p in result.top_predictions
                ]
            )
            st.dataframe(top_df, use_container_width=True, hide_index=True)

            st.caption(
                f"Uncertainty diagnostics (estimates): Normalized Entropy = {result.normalized_entropy:.3f} | "
                f"Top-1 vs Top-2 Margin = {result.top2_margin * 100:.1f}% | "
                f"Leaf Color Ratio = {result.leaf_color_ratio * 100:.1f}% | "
                f"Low-Confidence Threshold = {LOW_CONFIDENCE_THRESHOLD * 100:.0f}%"
            )

        st.divider()
        if result.gradcam_overlay is not None:
            st.markdown("### Explainable AI: Grad-CAM Visualization")
            st.write(
                "Warmer colors (red/yellow) highlight the image regions that most strongly "
                "contributed to the predicted class score. Cooler colors (blue) had lower influence."
            )
            g1, g2 = st.columns(2)
            with g1:
                st.image(pil_image, caption="Original Uploaded Leaf", use_container_width=True)
            with g2:
                st.image(
                    result.gradcam_overlay,
                    caption=f"Grad-CAM Overlay ({result.crop} - {result.disease})",
                    use_container_width=True,
                )

        st.divider()
        st.markdown("### Disease Symptoms & General Management Information")
        info = result.disease_info
        st.markdown(f"**Causal Agent:** {info.get('pathogen', 'N/A')}")

        sym_col, mgmt_col = st.columns(2)
        with sym_col:
            st.markdown("#### General Symptoms")
            for item in info.get("symptoms", []):
                st.markdown(f"- {item}")
        with mgmt_col:
            st.markdown("#### General Management Suggestions")
            for item in info.get("management", []):
                st.markdown(f"- {item}")

        refs = info.get("references", [])
        if refs:
            st.markdown("**Agricultural References:** " + " | ".join(refs))

        st.info(MEDICAL_AGRICULTURAL_DISCLAIMER)


def render_disease_info_page() -> None:
    st.title("📚 Plant Disease Information Library")
    st.info(MEDICAL_AGRICULTURAL_DISCLAIMER)

    crops = get_supported_crops(list(DISEASE_DATABASE.keys()))
    selected_crop = st.selectbox("Filter by Crop Category", options=["All Crops"] + crops)

    matching_labels = [
        lbl
        for lbl, meta in DISEASE_DATABASE.items()
        if selected_crop == "All Crops" or meta["crop"] == selected_crop
    ]

    selected_label = st.selectbox(
        "Select a Crop & Condition",
        options=matching_labels,
        format_func=lambda lbl: f"{DISEASE_DATABASE[lbl]['crop']} - {DISEASE_DATABASE[lbl]['disease']}",
    )

    info = get_disease_info(selected_label)
    st.divider()
    st.subheader(f"{info['crop']} - {info['disease']}")
    st.markdown(f"**Health Classification:** `{info['status']}`  |  **Pathogen / Cause:** {info['pathogen']}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Typical Visual Symptoms")
        for s in info["symptoms"]:
            st.markdown(f"- {s}")
    with c2:
        st.markdown("#### General Management Practices (Non-Prescriptive)")
        for m in info["management"]:
            st.markdown(f"- {m}")

    st.markdown("#### Extension & Reference Sources")
    for ref in info["references"]:
        st.markdown(f"- {ref}")

    st.caption(
        "Distinction Notice: General cultural and sanitation practices listed here are "
        "educational summaries from university extension publications, not site-specific "
        "agronomic prescriptions."
    )


def render_performance_page() -> None:
    st.title("📊 Model Performance & Comparison")
    st.write(
        "This dashboard reads actual held-out test metrics and plots generated by "
        "`python -m src.evaluate`. No metrics are hardcoded or simulated."
    )

    comparison = _load_json_if_exists(EVALUATION_DIR / "model_comparison.json")
    audit = _load_json_if_exists(EVALUATION_DIR / "dataset_audit_report.json")
    metadata = _load_json_if_exists(MODEL_METADATA_PATH)

    if audit:
        st.markdown("### Dataset Audit Summary (Actual Run)")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Unique Valid Images", audit.get("valid_unique_images", "N/A"))
        a2.metric("Classes", audit.get("num_classes", "N/A"))
        a3.metric("Corrupted Removed", audit.get("corrupted_images_removed", 0))
        a4.metric("Duplicates Removed", audit.get("duplicate_images_removed", 0))

    if not comparison:
        st.warning(
            "No evaluation results found in `results/evaluation/model_comparison.json` yet. "
            "Train and evaluate both models to populate real experimental metrics:"
        )
        st.code("python -m src.train --model both --cpu-fast\npython -m src.evaluate", language="bash")
    else:
        st.markdown("### Held-Out Test Set Comparison (Custom CNN vs. EfficientNetB0)")
        comp_df = pd.DataFrame(comparison)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        comp_chart = PLOTS_DIR / "cnn_vs_efficientnet_comparison.png"
        if comp_chart.exists():
            st.image(str(comp_chart), caption="Model Comparison on Held-Out Test Split", use_container_width=True)

        st.divider()
        st.markdown("### Training Curves & Confusion Matrices")
        for prefix, title in [
            ("efficientnet", "EfficientNetB0 (Transfer Learning)"),
            ("custom_cnn", "Custom CNN (Baseline)"),
        ]:
            acc_plot = PLOTS_DIR / f"{prefix}_accuracy_curve.png"
            loss_plot = PLOTS_DIR / f"{prefix}_loss_curve.png"
            cm_plot = PLOTS_DIR / f"{prefix}_confusion_matrix.png"
            report_csv = EVALUATION_DIR / f"{prefix}_classification_report.csv"

            if any(p.exists() for p in (acc_plot, loss_plot, cm_plot, report_csv)):
                st.markdown(f"#### {title}")
                p1, p2 = st.columns(2)
                if acc_plot.exists():
                    p1.image(str(acc_plot), use_container_width=True)
                if loss_plot.exists():
                    p2.image(str(loss_plot), use_container_width=True)
                if cm_plot.exists():
                    st.image(str(cm_plot), use_container_width=True)
                if report_csv.exists():
                    with st.expander(f"View Per-Class Classification Report ({title})"):
                        st.dataframe(pd.read_csv(report_csv, index_col=0), use_container_width=True)

    if metadata:
        with st.expander("Training Run Metadata (`models/model_metadata.json`)"):
            st.json(metadata)

    st.divider()
    st.markdown("### Why Accuracy Alone Is Insufficient for Plant Disease Classification")
    st.markdown(
        """
        - **Class Imbalance:** PlantVillage classes vary widely in image count. A model can score
          high overall accuracy while performing poorly on underrepresented disease categories.
        - **Asymmetric Cost of Errors:** Missing a rapidly spreading disease like *Potato Late Blight*
          (False Negative) is far costlier to a farmer than a false alarm (False Positive).
          **Recall** tracks missed infections; **Precision** tracks false alarms; **Macro F1-score**
          weights every disease class equally regardless of sample size.
        - **Visual Confusion Patterns:** A **Confusion Matrix** exposes visually similar disease pairs
          (such as *Tomato Early Blight* vs. *Target Spot* or *Septoria Leaf Spot*) that accuracy hides.
        """
    )


def render_about_page() -> None:
    st.title("ℹ️ About PlantCare AI")
    st.markdown(
        """
        **Project Title:** PlantCare AI: An Intelligent Plant Disease Detection and Classification
        System Using Deep Learning and Transfer Learning.

        ### Project Purpose
        Early identification of crop foliage diseases is vital for reducing preventable yield losses.
        PlantCare AI demonstrates an end-to-end, explainable computer vision pipeline - from dataset
        cleaning and leakage-free splitting to comparative model training, Grad-CAM explainability,
        automated testing, and interactive deployment.

        ### Technology Stack
        - **Language & Core ML:** Python, TensorFlow / Keras, Scikit-learn, NumPy, Pandas
        - **Architectures:** Custom 4-Block CNN (baseline) & EfficientNetB0 (ImageNet Transfer Learning + Fine-Tuning)
        - **Computer Vision & XAI:** OpenCV, Pillow, Gradient-weighted Class Activation Mapping (Grad-CAM)
        - **Visualization & UI:** Matplotlib, Seaborn, Streamlit
        - **Testing & Version Control:** Pytest, Git, GitHub

        ### Dataset Source & License
        - **PlantVillage Dataset** (Mohanty, Hughes & Salathe, 2016, *Frontiers in Plant Science*)
        - Repository: `https://github.com/spMohanty/PlantVillage-Dataset` (CC0 1.0 Public Domain)
        - 54,305+ leaf images across 14 crop species and 38 classes (26 diseased, 12 healthy).

        ### Key Limitations
        1. **Lab-to-Field Domain Gap:** PlantVillage photos were captured under controlled lighting on
           uniform backgrounds; real field photos with soil, shadows, overlapping leaves, or rain
           drops may reduce prediction reliability.
        2. **Closed-World Assumption:** Standard softmax classifiers always distribute probability
           across the 38 known classes. Unsupported crops or non-leaf images can still produce high
           softmax scores - our entropy/color OOD indicator is an estimate, not a guarantee.
        3. **Single-Label Assumption:** Real leaves can suffer from multiple simultaneous infections
           or abiotic nutrient deficiencies that mimic disease symptoms.
        4. **Not a Clinical/Agronomic Replacement:** Outputs are educational screening aids only.

        ### Developer Information
        - **Program:** B.Tech Computer Science (Artificial Intelligence & Machine Learning)
        - **Assessment Readiness:** Designed for independent technical review, local reproduction
          on Windows + VS Code, and technical viva defense.
        """
    )

    for diag_file, cap in [
        ("model_architecture.png", "Model Comparison: Custom CNN vs. EfficientNetB0"),
        ("data_flow_diagram.png", "Data Flow Diagram (Level 0 & Level 1)"),
    ]:
        p = DIAGRAMS_DIR / diag_file
        if p.exists():
            st.image(str(p), caption=cap, use_container_width=True)


def main() -> None:
    page, selected_model_path = render_sidebar()
    if page == "Home":
        render_home_page()
    elif page == "Disease Detection":
        render_detection_page(selected_model_path)
    elif page == "Disease Information":
        render_disease_info_page()
    elif page == "Model Performance":
        render_performance_page()
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
