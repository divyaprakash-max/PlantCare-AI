"""Unit tests for Grad-CAM heatmap generation on Custom CNN and EfficientNetB0."""

from __future__ import annotations

import numpy as np
from PIL import Image

from config.config import IMG_SIZE
from src.cnn_model import build_custom_cnn
from src.efficientnet_model import build_efficientnet_model
from src.gradcam import (
    compute_gradcam_heatmap,
    create_gradcam_overlay,
    find_last_conv_layer_name,
)
from src.preprocessing import preprocess_pil_image


def _sample_leaf_image() -> Image.Image:
    rng = np.random.default_rng(123)
    arr = rng.integers(20, 200, size=(256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def test_gradcam_on_custom_cnn() -> None:
    model = build_custom_cnn(num_classes=4)
    assert find_last_conv_layer_name(model) == "cnn_last_conv"

    pil_img = _sample_leaf_image()
    tensor = preprocess_pil_image(pil_img, target_size=IMG_SIZE, add_batch_dim=True)
    heatmap, cls_idx = compute_gradcam_heatmap(model, tensor)

    assert heatmap.ndim == 2
    assert 0 <= cls_idx < 4
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0001

    overlay, side_by_side = create_gradcam_overlay(pil_img, heatmap)
    assert overlay.shape == (256, 256, 3)
    assert overlay.dtype == np.uint8
    assert side_by_side.shape == (256, 256 * 2 + 6, 3)


def test_gradcam_on_efficientnetb0() -> None:
    model = build_efficientnet_model(num_classes=4, weights=None)
    assert find_last_conv_layer_name(model) == "top_conv"

    pil_img = _sample_leaf_image()
    tensor = preprocess_pil_image(pil_img, target_size=IMG_SIZE, add_batch_dim=True)
    heatmap, cls_idx = compute_gradcam_heatmap(model, tensor)

    assert heatmap.ndim == 2
    assert heatmap.shape == (7, 7)
    assert 0 <= cls_idx < 4
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0001

    overlay, side_by_side = create_gradcam_overlay(pil_img, heatmap)
    assert overlay.shape == (256, 256, 3)
    assert side_by_side.shape == (256, 518, 3)
