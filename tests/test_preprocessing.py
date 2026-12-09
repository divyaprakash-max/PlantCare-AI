"""Unit tests for image validation, preprocessing, and dataset cleaning."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from config.config import IMG_SIZE
from src.data_loader import create_stratified_splits, scan_and_clean_dataset
from src.preprocessing import (
    ImageValidationError,
    estimate_leaf_color_ratio,
    preprocess_pil_image,
    validate_and_load_image,
)


def _make_sample_image_bytes(
    size: tuple[int, int] = (256, 256),
    color: tuple[int, int, int] = (60, 160, 60),
    fmt: str = "JPEG",
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def test_valid_image_load_and_preprocessing(tmp_path: Path) -> None:
    img_path = tmp_path / "leaf.jpg"
    img_path.write_bytes(_make_sample_image_bytes((300, 260), (50, 150, 50)))

    pil_img = validate_and_load_image(img_path)
    assert pil_img.mode == "RGB"
    assert pil_img.size == (300, 260)

    tensor = preprocess_pil_image(pil_img, target_size=IMG_SIZE, add_batch_dim=True)
    assert tensor.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 255.0


def test_reject_unsupported_file_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image", encoding="utf-8")
    try:
        validate_and_load_image(bad_file)
        assert False, "Expected ImageValidationError for unsupported file extension"
    except ImageValidationError as exc:
        assert "Unsupported file format" in str(exc)


def test_reject_corrupted_image_bytes() -> None:
    try:
        validate_and_load_image(b"not-valid-jpeg-bytes", filename="corrupted.jpg")
        assert False, "Expected ImageValidationError for corrupted image"
    except ImageValidationError as exc:
        assert "corrupted" in str(exc).lower()


def test_reject_too_small_image() -> None:
    tiny = _make_sample_image_bytes((32, 32), fmt="PNG")
    try:
        validate_and_load_image(tiny, filename="tiny.png")
        assert False, "Expected ImageValidationError for image smaller than minimum resolution"
    except ImageValidationError as exc:
        assert "too small" in str(exc).lower()


def test_leaf_color_ratio_distinguishes_green_vs_blue() -> None:
    green_leaf = Image.new("RGB", (128, 128), color=(45, 165, 55))
    blue_screen = Image.new("RGB", (128, 128), color=(20, 40, 220))
    assert estimate_leaf_color_ratio(green_leaf) > 0.8
    assert estimate_leaf_color_ratio(blue_screen) < 0.05


def test_data_loader_removes_duplicates_corrupted_and_prevents_leakage(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    classes = ["Apple___Apple_scab", "Apple___healthy", "Tomato___Early_blight"]
    rng = np.random.default_rng(42)

    for cls_idx, cls in enumerate(classes):
        cdir = raw / cls
        cdir.mkdir(parents=True)
        for i in range(10):
            arr = rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{cls_idx}_{i}.png")
        dup_src = (cdir / f"img_{cls_idx}_0.png").read_bytes()
        (cdir / f"img_{cls_idx}_dup.png").write_bytes(dup_src)
        (cdir / f"corrupt_{cls_idx}.jpg").write_bytes(b"corrupt_data")

    df, report = scan_and_clean_dataset(raw_dir=raw)
    assert report.valid_unique_images == 30
    assert report.duplicate_images_removed == 3
    assert report.corrupted_images_removed == 3

    train_df, val_df, test_df, class_names = create_stratified_splits(
        df, output_dir=tmp_path / "splits"
    )
    assert len(class_names) == 3
    assert len(train_df) + len(val_df) + len(test_df) == 30
    assert set(train_df["sha256"]).isdisjoint(set(val_df["sha256"]))
    assert set(train_df["sha256"]).isdisjoint(set(test_df["sha256"]))
    assert set(val_df["sha256"]).isdisjoint(set(test_df["sha256"]))
