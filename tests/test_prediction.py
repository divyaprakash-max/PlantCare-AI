"""Unit tests for model loading, prediction output shapes, and confidence validity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.cnn_model import build_custom_cnn
from src.predict import ModelNotAvailableError, PlantDiseasePredictor


def test_missing_model_raises_clear_error(tmp_path: Path) -> None:
    try:
        PlantDiseasePredictor(
            model_path=tmp_path / "nonexistent.keras",
            class_names_path=tmp_path / "class_names.json",
        )
        assert False, "Expected ModelNotAvailableError when model file is missing"
    except ModelNotAvailableError as exc:
        assert "not found" in str(exc).lower()


def test_model_save_load_and_prediction_contract(tmp_path: Path) -> None:
    class_names = [
        "Apple___Apple_scab",
        "Apple___healthy",
        "Tomato___Early_blight",
        "Tomato___healthy",
    ]
    model = build_custom_cnn(num_classes=len(class_names))
    model_path = tmp_path / "test_cnn.keras"
    cls_path = tmp_path / "class_names.json"

    model.save(model_path)
    cls_path.write_text(json.dumps(class_names), encoding="utf-8")

    predictor = PlantDiseasePredictor(model_path=model_path, class_names_path=cls_path)

    rng = np.random.default_rng(7)
    arr = rng.integers(30, 180, size=(240, 240, 3), dtype=np.uint8)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + 50, 0, 255)
    sample_img = Image.fromarray(arr)

    result = predictor.predict(sample_img, top_k=3, include_gradcam=False)

    assert result.raw_label in class_names
    assert result.status in ("Healthy", "Diseased")
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.confidence_percent <= 100.0
    assert len(result.top_predictions) == 3
    confs = [p.confidence for p in result.top_predictions]
    assert confs == sorted(confs, reverse=True)
    assert sum(confs) <= 1.0001
    assert 0.0 <= result.normalized_entropy <= 1.0
    assert "symptoms" in result.disease_info
    assert "management" in result.disease_info
