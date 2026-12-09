"""Image validation, deterministic preprocessing, and training augmentation.

Both the Custom CNN (via internal `layers.Rescaling(1.0 / 255.0)`) and
EfficientNetB0 (via built-in Keras rescaling/normalization layers) expect
float32 RGB image tensors in [0.0, 255.0] with shape (224, 224, 3).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config.config import (
    ALLOWED_EXTENSIONS,
    IMG_SIZE,
    MAX_IMAGE_FILE_MB,
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
)


class ImageValidationError(ValueError):
    """Raised when an uploaded or disk image fails safety or integrity checks."""


def validate_file_extension(filename: str) -> None:
    """Reject files whose extension is not in ALLOWED_EXTENSIONS."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(ALLOWED_EXTENSIONS)
        raise ImageValidationError(
            f"Unsupported file format '{suffix or 'unknown'}'. "
            f"Please upload a valid image ({allowed_str})."
        )


def validate_and_load_image(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
) -> Image.Image:
    """Validate file format, size, integrity, and dimensions, returning an RGB PIL Image."""
    raw_bytes: bytes

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise ImageValidationError(f"Image file not found: {path}")
        validate_file_extension(path.name)
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > MAX_IMAGE_FILE_MB:
            raise ImageValidationError(
                f"Image file size ({file_size_mb:.2f} MB) exceeds the "
                f"{MAX_IMAGE_FILE_MB:.0f} MB limit."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        if filename:
            validate_file_extension(filename)
        if len(source) == 0:
            raise ImageValidationError("Uploaded image file is empty.")
        if len(source) / (1024 * 1024) > MAX_IMAGE_FILE_MB:
            raise ImageValidationError(
                f"Image exceeds the {MAX_IMAGE_FILE_MB:.0f} MB size limit."
            )
        raw_bytes = source
    elif hasattr(source, "read"):
        inferred_name = filename or getattr(source, "name", None)
        if inferred_name:
            validate_file_extension(inferred_name)
        current_pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if current_pos is not None and hasattr(source, "seek"):
            source.seek(current_pos)
        if not raw_bytes:
            raise ImageValidationError("Uploaded image stream is empty.")
        if len(raw_bytes) / (1024 * 1024) > MAX_IMAGE_FILE_MB:
            raise ImageValidationError(
                f"Image exceeds the {MAX_IMAGE_FILE_MB:.0f} MB size limit."
            )
    else:
        raise ImageValidationError(
            "Unsupported image input type. Expected a file path, bytes, or binary stream."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            verify_img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "The image appears to be corrupted or is not a valid JPG/PNG image."
        ) from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}px) are too small. "
                    f"Minimum required resolution is {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}px."
                )
            rgb_img = img.convert("RGB")
            rgb_img.load()
            return rgb_img
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Failed to decode image cleanly: {exc}") from exc


def preprocess_pil_image(
    image: Image.Image,
    target_size: tuple[int, int] = IMG_SIZE,
    add_batch_dim: bool = True,
) -> np.ndarray:
    """Convert an RGB PIL Image into a model-ready float32 tensor in [0.0, 255.0]."""
    if not isinstance(image, Image.Image):
        raise ImageValidationError("Expected a PIL.Image.Image instance.")

    rgb_image = image.convert("RGB") if image.mode != "RGB" else image
    resized = rgb_image.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if arr.shape != (target_size[0], target_size[1], 3):
        raise ImageValidationError(
            f"Unexpected preprocessed tensor shape {arr.shape}; "
            f"expected {(target_size[0], target_size[1], 3)}."
        )
    if not np.isfinite(arr).all():
        raise ImageValidationError("Preprocessed image contains NaN or Inf pixel values.")

    if add_batch_dim:
        arr = np.expand_dims(arr, axis=0)
    return arr


def estimate_leaf_color_ratio(image: Image.Image) -> float:
    """Compute a soft heuristic ratio of plant-like pixels (green/yellow/brown leaf tones).

    Strictly a heuristic signal used alongside predictive entropy; NOT a guarantee.
    """
    rgb = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    hue = np.zeros_like(max_c)
    non_zero = delta > 1e-5
    r_max = non_zero & (max_c == r)
    g_max = non_zero & (max_c == g)
    b_max = non_zero & (max_c == b)
    hue[r_max] = (60.0 * ((g[r_max] - b[r_max]) / delta[r_max])) % 360.0
    hue[g_max] = (60.0 * ((b[g_max] - r[g_max]) / delta[g_max]) + 120.0) % 360.0
    hue[b_max] = (60.0 * ((r[b_max] - g[b_max]) / delta[b_max]) + 240.0) % 360.0

    sat = np.where(max_c > 1e-5, delta / max_c, 0.0)
    val = max_c

    leaf_mask = (hue >= 22.0) & (hue <= 165.0) & (sat >= 0.12) & (val >= 0.10)
    return float(np.mean(leaf_mask))


def build_training_augmentation_layer(seed: int = 42):
    """Build a Keras Sequential augmentation pipeline applied strictly to training batches."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
            tf.keras.layers.RandomRotation(0.15, seed=seed),
            tf.keras.layers.RandomZoom(height_factor=(-0.12, 0.12), seed=seed),
            tf.keras.layers.RandomContrast(0.15, seed=seed),
        ],
        name="training_data_augmentation",
    )
