"""Dataset auditing, duplicate/corruption filtering, stratified splitting, and tf.data pipelines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from config.config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_BATCH_SIZE,
    IMG_SIZE,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLITS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.preprocessing import build_training_augmentation_layer


@dataclass
class DatasetAuditReport:
    """Summary of real dataset inspection statistics (never fabricated)."""

    source_dir: str
    total_files_scanned: int
    valid_unique_images: int
    corrupted_images_removed: int
    duplicate_images_removed: int
    num_classes: int
    class_counts: dict[str, int]
    train_count: int = 0
    val_count: int = 0
    test_count: int = 0


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def scan_and_clean_dataset(
    raw_dir: str | Path = RAW_DATA_DIR,
    selected_classes: list[str] | None = None,
    max_per_class: int | None = None,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, DatasetAuditReport]:
    """Scan class-organized folders, remove corrupted/duplicate images, and return a DataFrame."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {raw_path}. "
            "See data/dataset_instructions.md for download steps."
        )

    class_dirs = sorted([p for p in raw_path.iterdir() if p.is_dir()])
    if selected_classes:
        selected_set = set(selected_classes)
        class_dirs = [d for d in class_dirs if d.name in selected_set]

    if not class_dirs:
        raise ValueError(f"No class subdirectories found inside {raw_path}.")

    seen_hashes: set[str] = set()
    records: list[dict[str, str]] = []
    total_scanned = 0
    corrupted_count = 0
    duplicate_count = 0

    for class_dir in class_dirs:
        class_name = class_dir.name
        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        for img_path in files:
            total_scanned += 1
            if not _is_valid_image(img_path):
                corrupted_count += 1
                continue
            digest = _sha256_file(img_path)
            if digest in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(digest)
            records.append(
                {
                    "filepath": str(img_path.resolve()),
                    "label": class_name,
                    "sha256": digest,
                }
            )

    if not records:
        raise ValueError(f"No valid images were found inside {raw_path}.")

    df = pd.DataFrame(records)

    if max_per_class is not None and max_per_class > 0:
        sampled_groups = []
        for _, grp in df.groupby("label", sort=True):
            n_take = min(len(grp), max_per_class)
            sampled_groups.append(grp.sample(n=n_take, random_state=seed))
        df = pd.concat(sampled_groups, ignore_index=True)

    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    df["label_idx"] = df["label"].map(label_to_idx)

    class_counts = df["label"].value_counts().sort_index().to_dict()
    report = DatasetAuditReport(
        source_dir=str(raw_path.resolve()),
        total_files_scanned=total_scanned,
        valid_unique_images=len(df),
        corrupted_images_removed=corrupted_count,
        duplicate_images_removed=duplicate_count,
        num_classes=len(class_names),
        class_counts={k: int(v) for k, v in class_counts.items()},
    )
    return df, report


def create_stratified_splits(
    df: pd.DataFrame,
    output_dir: str | Path = SPLITS_DIR,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Create leakage-free stratified 70/15/15 train/validation/test CSV manifests."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.4f}.")

    min_class_count = int(df["label"].value_counts().min())
    if min_class_count < 3:
        raise ValueError(
            f"Each class requires at least 3 valid images for 3-way stratified splitting "
            f"(minimum found: {min_class_count})."
        )

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label_idx"],
        random_state=seed,
    )

    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label_idx"],
        random_state=seed,
    )

    train_hashes = set(train_df["sha256"])
    val_hashes = set(val_df["sha256"])
    test_hashes = set(test_df["sha256"])
    assert train_hashes.isdisjoint(val_hashes), "Data leakage detected between train and val!"
    assert train_hashes.isdisjoint(test_hashes), "Data leakage detected between train and test!"
    assert val_hashes.isdisjoint(test_hashes), "Data leakage detected between val and test!"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(out_path / "train_split.csv", index=False)
    val_df.to_csv(out_path / "val_split.csv", index=False)
    test_df.to_csv(out_path / "test_split.csv", index=False)

    class_names = sorted(df["label"].unique().tolist())
    (out_path / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    return train_df, val_df, test_df, class_names


def save_audit_report(report: DatasetAuditReport, output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def build_tf_dataset(
    split_df: pd.DataFrame,
    img_size: tuple[int, int] = IMG_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = RANDOM_SEED,
):
    """Build a TensorFlow `tf.data.Dataset` yielding `(float32 [0,255] image, int label_idx)`."""
    import tensorflow as tf

    filepaths = split_df["filepath"].astype(str).tolist()
    labels = split_df["label_idx"].astype(int).tolist()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(filepaths), seed=seed, reshuffle_each_iteration=True)

    def _decode_and_resize(filepath, label):
        img_bytes = tf.io.read_file(filepath)
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, size=img_size, method="bilinear")
        img = tf.cast(img, tf.float32)
        return img, tf.cast(label, tf.int32)

    ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if augment:
        aug_layer = build_training_augmentation_layer(seed=seed)
        ds = ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
