"""End-to-end training pipeline for Custom CNN and EfficientNetB0 models.

Usage examples (from the PlantCare-AI root folder):
    python -m src.train --model both
    python -m src.train --model both --cpu-fast
    python -m src.train --model efficientnet --max-per-class 200 --head-epochs 8 --finetune-epochs 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config.config import (
    CLASS_NAMES_PATH,
    CNN_EPOCHS,
    CNN_MODEL_PATH,
    CPU_FAST_CONFIG,
    DEFAULT_BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EFFICIENTNET_FINETUNE_EPOCHS,
    EFFICIENTNET_HEAD_EPOCHS,
    EFFICIENTNET_MODEL_PATH,
    EFFICIENTNET_UNFREEZE_LAYERS,
    EVALUATION_DIR,
    IMG_SIZE,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REDUCE_LR_PATIENCE,
    SPLITS_DIR,
)
from src.cnn_model import build_custom_cnn
from src.data_loader import (
    build_tf_dataset,
    create_stratified_splits,
    save_audit_report,
    scan_and_clean_dataset,
)
from src.efficientnet_model import build_efficientnet_model, unfreeze_for_fine_tuning


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _compute_balanced_class_weights(labels: np.ndarray) -> dict[int, float]:
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def _build_callbacks(checkpoint_path: Path, csv_log_path: Path) -> list[tf.keras.callbacks.Callback]:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    csv_log_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(csv_log_path), append=False),
    ]


def _serialize_history(history_dict: dict[str, list]) -> dict[str, list[float]]:
    return {k: [float(v) for v in vals] for k, vals in history_dict.items()}


def train_custom_cnn(
    train_ds,
    val_ds,
    num_classes: int,
    class_weights: dict[int, float],
    epochs: int,
    model_output_path: Path = CNN_MODEL_PATH,
    eval_dir: Path = EVALUATION_DIR,
) -> dict:
    print("\n=== Training Custom CNN Baseline ===")
    start_time = time.perf_counter()
    model = build_custom_cnn(num_classes=num_classes)
    callbacks = _build_callbacks(
        checkpoint_path=model_output_path,
        csv_log_path=eval_dir / "custom_cnn_training_log.csv",
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed_sec = round(time.perf_counter() - start_time, 2)

    hist_data = _serialize_history(history.history)
    (eval_dir / "custom_cnn_history.json").write_text(
        json.dumps(hist_data, indent=2), encoding="utf-8"
    )
    return {
        "model_name": "Custom CNN",
        "model_path": str(model_output_path),
        "epochs_completed": len(hist_data.get("loss", [])),
        "training_seconds": elapsed_sec,
        "best_val_accuracy": max(hist_data.get("val_accuracy", [0.0])),
        "best_val_loss": min(hist_data.get("val_loss", [float("inf")])),
    }


def train_efficientnet(
    train_ds,
    val_ds,
    num_classes: int,
    class_weights: dict[int, float],
    head_epochs: int,
    finetune_epochs: int,
    unfreeze_layers: int,
    weights: str | None = "imagenet",
    model_output_path: Path = EFFICIENTNET_MODEL_PATH,
    eval_dir: Path = EVALUATION_DIR,
) -> dict:
    print("\n=== EfficientNetB0 Stage-1 Head Training (Frozen Backbone) ===")
    start_time = time.perf_counter()
    model = build_efficientnet_model(num_classes=num_classes, weights=weights)

    stage1_callbacks = _build_callbacks(
        checkpoint_path=model_output_path,
        csv_log_path=eval_dir / "efficientnet_stage1_log.csv",
    )
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=stage1_callbacks,
        verbose=1,
    )

    combined_history: dict[str, list[float]] = _serialize_history(hist1.history)
    stage1_len = len(combined_history.get("loss", []))

    if finetune_epochs > 0:
        print(
            f"\n=== EfficientNetB0 Stage-2 Fine-Tuning "
            f"(Unfreezing top {unfreeze_layers} layers) ==="
        )
        model = unfreeze_for_fine_tuning(
            model, num_layers_to_unfreeze=unfreeze_layers
        )
        stage2_callbacks = _build_callbacks(
            checkpoint_path=model_output_path,
            csv_log_path=eval_dir / "efficientnet_stage2_log.csv",
        )
        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=stage1_len + finetune_epochs,
            initial_epoch=stage1_len,
            class_weight=class_weights,
            callbacks=stage2_callbacks,
            verbose=1,
        )
        for key, vals in _serialize_history(hist2.history).items():
            combined_history.setdefault(key, []).extend(vals)

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    combined_history["fine_tune_start_epoch"] = [stage1_len]
    (eval_dir / "efficientnet_history.json").write_text(
        json.dumps(combined_history, indent=2), encoding="utf-8"
    )
    return {
        "model_name": "EfficientNetB0",
        "model_path": str(model_output_path),
        "stage1_epochs": stage1_len,
        "total_epochs_completed": len(combined_history.get("loss", [])),
        "unfrozen_backbone_layers": unfreeze_layers,
        "training_seconds": elapsed_sec,
        "best_val_accuracy": max(combined_history.get("val_accuracy", [0.0])),
        "best_val_loss": min(combined_history.get("val_loss", [float("inf")])),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PlantCare AI deep learning models.")
    parser.add_argument("--model", choices=["cnn", "efficientnet", "both"], default="both")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--cpu-fast", action="store_true")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--cnn-epochs", type=int, default=CNN_EPOCHS)
    parser.add_argument("--head-epochs", type=int, default=EFFICIENTNET_HEAD_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=EFFICIENTNET_FINETUNE_EPOCHS)
    parser.add_argument("--unfreeze-layers", type=int, default=EFFICIENTNET_UNFREEZE_LAYERS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seeds(args.seed)

    max_per_class = args.max_per_class
    batch_size = args.batch_size
    cnn_epochs = args.cnn_epochs
    head_epochs = args.head_epochs
    finetune_epochs = args.finetune_epochs
    unfreeze_layers = args.unfreeze_layers

    if args.cpu_fast:
        print("[INFO] Running in CPU-Fast balanced subset mode.")
        max_per_class = max_per_class or CPU_FAST_CONFIG["max_images_per_class"]
        batch_size = CPU_FAST_CONFIG["batch_size"]
        cnn_epochs = CPU_FAST_CONFIG["cnn_epochs"]
        head_epochs = CPU_FAST_CONFIG["efficientnet_head_epochs"]
        finetune_epochs = CPU_FAST_CONFIG["efficientnet_finetune_epochs"]
        unfreeze_layers = CPU_FAST_CONFIG["unfreeze_layers"]

    print(f"[INFO] Scanning and cleaning dataset at: {args.data_dir}")
    df, audit_report = scan_and_clean_dataset(
        raw_dir=args.data_dir, max_per_class=max_per_class, seed=args.seed
    )
    train_df, val_df, test_df, class_names = create_stratified_splits(
        df, output_dir=SPLITS_DIR, seed=args.seed
    )
    audit_report.train_count = len(train_df)
    audit_report.val_count = len(val_df)
    audit_report.test_count = len(test_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    save_audit_report(audit_report, EVALUATION_DIR / "dataset_audit_report.json")
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    print(
        f"[INFO] Valid unique images: {audit_report.valid_unique_images} | "
        f"Corrupted removed: {audit_report.corrupted_images_removed} | "
        f"Duplicates removed: {audit_report.duplicate_images_removed}"
    )
    print(
        f"[INFO] Stratified splits -> Train: {len(train_df)}, "
        f"Val: {len(val_df)}, Test: {len(test_df)} ({len(class_names)} classes)"
    )

    train_ds = build_tf_dataset(
        train_df, img_size=IMG_SIZE, batch_size=batch_size, shuffle=True, augment=True, seed=args.seed
    )
    val_ds = build_tf_dataset(
        val_df, img_size=IMG_SIZE, batch_size=batch_size, shuffle=False, augment=False, seed=args.seed
    )
    class_weights = _compute_balanced_class_weights(train_df["label_idx"].to_numpy())

    training_summary: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "cpu_fast_mode": args.cpu_fast,
        "max_per_class": max_per_class,
        "batch_size": batch_size,
        "num_classes": len(class_names),
        "models_trained": {},
    }

    if args.model in ("cnn", "both"):
        training_summary["models_trained"]["custom_cnn"] = train_custom_cnn(
            train_ds=train_ds, val_ds=val_ds, num_classes=len(class_names),
            class_weights=class_weights, epochs=cnn_epochs,
        )

    if args.model in ("efficientnet", "both"):
        training_summary["models_trained"]["efficientnetb0"] = train_efficientnet(
            train_ds=train_ds, val_ds=val_ds, num_classes=len(class_names),
            class_weights=class_weights, head_epochs=head_epochs,
            finetune_epochs=finetune_epochs, unfreeze_layers=unfreeze_layers,
        )

    MODEL_METADATA_PATH.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Training complete. Metadata saved to {MODEL_METADATA_PATH}")
    print("Next step: Run `python -m src.evaluate` to evaluate on the held-out test set.")


if __name__ == "__main__":
    main()
