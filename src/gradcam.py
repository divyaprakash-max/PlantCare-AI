"""Gradient-weighted Class Activation Mapping (Grad-CAM) for PlantCare AI."""

from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image


def find_last_conv_layer_name(model: tf.keras.Model) -> str:
    """Automatically locate the final spatial convolutional layer for Grad-CAM."""
    layer_names = {layer.name for layer in model.layers}
    for preferred in ("top_conv", "cnn_last_conv"):
        if preferred in layer_names:
            return preferred

    for layer in reversed(model.layers):
        if isinstance(
            layer,
            (
                tf.keras.layers.Conv2D,
                tf.keras.layers.DepthwiseConv2D,
                tf.keras.layers.SeparableConv2D,
            ),
        ):
            return layer.name

    raise ValueError(
        "No 2D convolutional layer found in the model for Grad-CAM generation."
    )


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    preprocessed_image: np.ndarray,
    class_index: int | None = None,
    last_conv_layer_name: str | None = None,
) -> tuple[np.ndarray, int]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for the given preprocessed image."""
    if preprocessed_image.ndim == 3:
        preprocessed_image = np.expand_dims(preprocessed_image, axis=0)

    conv_layer_name = last_conv_layer_name or find_last_conv_layer_name(model)
    target_conv_layer = model.get_layer(conv_layer_name)

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_conv_layer.output, model.output],
    )

    img_tensor = tf.cast(preprocessed_image, tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]).numpy())
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError(
            f"Grad-CAM gradient computation returned None for layer '{conv_layer_name}'."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)

    max_val = tf.reduce_max(heatmap)
    if float(max_val.numpy()) > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    return heatmap.numpy().astype(np.float32), int(class_index)


def create_gradcam_overlay(
    original_image: Image.Image | np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    colormap: int = cv2.COLORMAP_JET,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay a [0, 1] Grad-CAM heatmap onto the original RGB leaf image."""
    if isinstance(original_image, Image.Image):
        orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
    else:
        orig_rgb = np.asarray(original_image, dtype=np.uint8)

    height, width = orig_rgb.shape[:2]
    heatmap_clipped = np.clip(heatmap, 0.0, 1.0)
    heatmap_resized = cv2.resize(heatmap_clipped, (width, height), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))

    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - alpha, colored_rgb, alpha, 0)

    divider = np.full((height, 6, 3), 255, dtype=np.uint8)
    side_by_side = np.concatenate([orig_rgb, divider, overlay_rgb], axis=1)
    return overlay_rgb, side_by_side
