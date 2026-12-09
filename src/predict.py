"""Prediction engine with safety validations, uncertainty warnings, and Grad-CAM."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import tensorflow as tf
from PIL import Image

from config.config import (
    CLASS_NAMES_PATH,
    EFFICIENTNET_MODEL_PATH,
    IMG_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MARGIN_AMBIGUITY_THRESHOLD,
    MIN_LEAF_COLOR_RATIO,
    NORMALIZED_ENTROPY_OOD_THRESHOLD,
)
from src.disease_info import (
    MEDICAL_AGRICULTURAL_DISCLAIMER,
    get_disease_info,
    parse_class_label,
)
from src.gradcam import compute_gradcam_heatmap, create_gradcam_overlay
from src.preprocessing import (
    estimate_leaf_color_ratio,
    preprocess_pil_image,
    validate_and_load_image,
)


class ModelNotAvailableError(FileNotFoundError):
    """Raised when a required trained model file or class mapping is missing."""


@dataclass
class TopPrediction:
    rank: int
    raw_label: str
    crop: str
    disease: str
    is_healthy: bool
    confidence: float
    confidence_percent: float


@dataclass
class PredictionResult:
    crop: str
    disease: str
    raw_label: str
    status: str
    confidence: float
    confidence_percent: float
    top_predictions: list[TopPrediction]
    disease_info: dict[str, Any]
    normalized_entropy: float
    top2_margin: float
    leaf_color_ratio: float
    is_low_confidence: bool
    is_possible_ood: bool
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = MEDICAL_AGRICULTURAL_DISCLAIMER
    gradcam_heatmap: np.ndarray | None = None
    gradcam_overlay: np.ndarray | None = None
    gradcam_side_by_side: np.ndarray | None = None


def compute_normalized_entropy(probabilities: np.ndarray) -> float:
    """Compute normalized Shannon entropy H(p) / log(K) in [0.0, 1.0]."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    num_classes = len(probs)
    if num_classes <= 1:
        return 0.0
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(np.clip(entropy / math.log(num_classes), 0.0, 1.0))


class PlantDiseasePredictor:
    """Loads a trained Keras model and runs validated predictions + Grad-CAM."""

    def __init__(
        self,
        model_path: str | Path = EFFICIENTNET_MODEL_PATH,
        class_names_path: str | Path = CLASS_NAMES_PATH,
        model: tf.keras.Model | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)

        if model is not None and class_names is not None:
            self.model = model
            self.class_names = list(class_names)
        else:
            self.model, self.class_names = self._load_artifacts()

        output_units = int(self.model.output_shape[-1])
        if output_units != len(self.class_names):
            raise ValueError(
                f"Model output dimension ({output_units}) does not match number of "
                f"class labels ({len(self.class_names)})."
            )

    def _load_artifacts(self) -> tuple[tf.keras.Model, list[str]]:
        if not self.model_path.exists():
            raise ModelNotAvailableError(
                f"Trained model file not found at '{self.model_path}'. "
                "Please train the model using `python -m src.train` or download "
                "the trained model artifact into the `models/` directory."
            )
        if not self.class_names_path.exists():
            raise ModelNotAvailableError(
                f"Class label mapping file not found at '{self.class_names_path}'. "
                "Ensure `models/class_names.json` matches the trained model."
            )

        try:
            class_names = json.loads(self.class_names_path.read_text(encoding="utf-8"))
            if not isinstance(class_names, list) or not all(
                isinstance(c, str) for c in class_names
            ):
                raise ValueError("class_names.json must contain a JSON list of strings.")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read class names from '{self.class_names_path}': {exc}"
            ) from exc

        try:
            model = tf.keras.models.load_model(self.model_path, compile=False)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Keras model from '{self.model_path}': {exc}"
            ) from exc

        return model, class_names

    def predict(
        self,
        image_source: str | Path | bytes | BinaryIO | Image.Image,
        filename: str | None = None,
        top_k: int = 3,
        include_gradcam: bool = True,
    ) -> PredictionResult:
        """Validate, preprocess, classify, assess uncertainty, and explain a leaf image."""
        if isinstance(image_source, Image.Image):
            pil_image = image_source.convert("RGB")
        else:
            pil_image = validate_and_load_image(image_source, filename=filename)

        tensor = preprocess_pil_image(pil_image, target_size=IMG_SIZE, add_batch_dim=True)
        raw_preds = self.model.predict(tensor, verbose=0)
        probs = np.asarray(raw_preds[0], dtype=np.float64)

        if not np.isfinite(probs).all():
            raise RuntimeError("Model returned non-finite prediction probabilities.")
        prob_sum = float(np.sum(probs))
        if prob_sum <= 0.0:
            raise RuntimeError("Model returned zero-sum probability vector.")
        probs = np.clip(probs / prob_sum, 0.0, 1.0)

        k = min(max(1, top_k), len(self.class_names))
        sorted_indices = np.argsort(probs)[::-1]
        top_indices = sorted_indices[:k]

        top_predictions: list[TopPrediction] = []
        for rank_idx, cls_idx in enumerate(top_indices, start=1):
            raw_lbl = self.class_names[int(cls_idx)]
            crop, disease, is_healthy = parse_class_label(raw_lbl)
            prob_val = float(probs[int(cls_idx)])
            top_predictions.append(
                TopPrediction(
                    rank=rank_idx,
                    raw_label=raw_lbl,
                    crop=crop,
                    disease=disease,
                    is_healthy=is_healthy,
                    confidence=prob_val,
                    confidence_percent=round(prob_val * 100.0, 2),
                )
            )

        best = top_predictions[0]
        second_prob = float(probs[int(sorted_indices[1])]) if len(sorted_indices) > 1 else 0.0
        top2_margin = best.confidence - second_prob
        norm_entropy = compute_normalized_entropy(probs)
        leaf_ratio = estimate_leaf_color_ratio(pil_image)

        warnings_list: list[str] = []
        is_low_conf = best.confidence < LOW_CONFIDENCE_THRESHOLD
        if is_low_conf:
            warnings_list.append(
                f"Low confidence ({best.confidence_percent:.1f}% < "
                f"{LOW_CONFIDENCE_THRESHOLD * 100:.0f}%): The leaf image may be blurry, "
                "poorly lit, early-stage, or visually ambiguous. Treat this result cautiously."
            )

        if top2_margin < MARGIN_AMBIGUITY_THRESHOLD and len(top_predictions) > 1:
            warnings_list.append(
                f"Close alternative class detected: '{top_predictions[1].crop} - "
                f"{top_predictions[1].disease}' ({top_predictions[1].confidence_percent:.1f}%) "
                "is close to the top prediction."
            )

        is_possible_ood = (
            norm_entropy > NORMALIZED_ENTROPY_OOD_THRESHOLD
            or leaf_ratio < MIN_LEAF_COLOR_RATIO
        )
        if is_possible_ood:
            warnings_list.append(
                "Possible Out-of-Distribution (OOD) image estimate: The model's "
                f"uncertainty (normalized entropy={norm_entropy:.2f}) or low plant-foliage "
                f"color signal ({leaf_ratio * 100:.1f}%) suggests this photo may belong to an "
                "unsupported crop, complex field background, or non-leaf object. Note: This "
                "OOD check is a heuristic estimate, not a guarantee."
            )

        info = get_disease_info(best.raw_label)

        heatmap = None
        overlay = None
        side_by_side = None
        if include_gradcam:
            try:
                heatmap, _ = compute_gradcam_heatmap(
                    model=self.model,
                    preprocessed_image=tensor,
                    class_index=int(top_indices[0]),
                )
                overlay, side_by_side = create_gradcam_overlay(pil_image, heatmap)
            except Exception as exc:
                warnings_list.append(
                    f"Grad-CAM explanation could not be generated for this image: {exc}"
                )

        return PredictionResult(
            crop=best.crop,
            disease=best.disease,
            raw_label=best.raw_label,
            status="Healthy" if best.is_healthy else "Diseased",
            confidence=best.confidence,
            confidence_percent=best.confidence_percent,
            top_predictions=top_predictions,
            disease_info=info,
            normalized_entropy=round(norm_entropy, 4),
            top2_margin=round(top2_margin, 4),
            leaf_color_ratio=round(leaf_ratio, 4),
            is_low_confidence=is_low_conf,
            is_possible_ood=is_possible_ood,
            warnings=warnings_list,
            gradcam_heatmap=heatmap,
            gradcam_overlay=overlay,
            gradcam_side_by_side=side_by_side,
        )
