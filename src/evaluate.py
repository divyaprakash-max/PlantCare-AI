"""Model evaluation, visualization, and Custom CNN vs. EfficientNetB0 comparison.

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config.config import (
    CLASS_NAMES_PATH,
    CNN_MODEL_PATH,
    DEFAULT_BATCH_SIZE,
    EFFICIENTNET_MODEL_PATH,
    EVALUATION_DIR,
    IMG_SIZE,
    PLOTS_DIR,
    SPLITS_DIR,
)
from src.data_loader import build_tf_dataset


def plot_training_curves(
    history_json_path: Path,
    model_label: str,
    prefix: str,
    plots_dir: Path = PLOTS_DIR,
) -> list[str]:
    if not history_json_path.exists():
        return []

    history = json.loads(history_json_path.read_text(encoding="utf-8"))
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    ft_epoch = history.get("fine_tune_start_epoch", [None])[0]

    if not acc or not loss:
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(acc) + 1))
    saved_paths: list[str] = []

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(epochs, acc, marker="o", linewidth=2, label="Training Accuracy", color="#1b5e20")
    ax.plot(epochs, val_acc, marker="s", linewidth=2, label="Validation Accuracy", color="#0277bd")
    if ft_epoch is not None and 0 < ft_epoch < len(epochs):
        ax.axvline(ft_epoch + 0.5, color="#e65100", linestyle="--", label="Fine-Tuning Start")
    ax.set_title(f"{model_label} - Training & Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    acc_path = plots_dir / f"{prefix}_accuracy_curve.png"
    fig.savefig(acc_path)
    plt.close(fig)
    saved_paths.append(str(acc_path))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(epochs, loss, marker="o", linewidth=2, label="Training Loss", color="#b71c1c")
    ax.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation Loss", color="#f57c00")
    if ft_epoch is not None and 0 < ft_epoch < len(epochs):
        ax.axvline(ft_epoch + 0.5, color="#37474f", linestyle="--", label="Fine-Tuning Start")
    ax.set_title(f"{model_label} - Training & Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparse Categorical Cross-Entropy Loss")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    loss_path = plots_dir / f"{prefix}_loss_curve.png"
    fig.savefig(loss_path)
    plt.close(fig)
    saved_paths.append(str(loss_path))

    return saved_paths


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    model_label: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)
    fig_dim = max(8, min(22, int(n_classes * 0.55)))
    annot = n_classes <= 15

    short_labels = [
        lbl.replace("___", " | ").replace("_", " ")[:32] for lbl in class_names
    ]

    fig, ax = plt.subplots(figsize=(fig_dim, fig_dim * 0.85), dpi=150)
    sns.heatmap(
        cm, annot=annot, fmt="d", cmap="YlGn",
        xticklabels=short_labels, yticklabels=short_labels, cbar=True, ax=ax,
    )
    ax.set_title(f"{model_label} - Test Set Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def evaluate_single_model(
    model: tf.keras.Model,
    test_ds,
    y_true: np.ndarray,
    class_names: list[str],
    model_label: str,
    prefix: str,
    eval_dir: Path = EVALUATION_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict:
    eval_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    label_indices = list(range(len(class_names)))
    report_dict = classification_report(
        y_true, y_pred, labels=label_indices, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        y_true, y_pred, labels=label_indices, target_names=class_names, zero_division=0,
    )

    (eval_dir / f"{prefix}_classification_report.txt").write_text(report_text, encoding="utf-8")
    pd.DataFrame(report_dict).transpose().to_csv(eval_dir / f"{prefix}_classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    np.save(eval_dir / f"{prefix}_confusion_matrix.npy", cm)
    plot_confusion_matrix(
        cm=cm, class_names=class_names, model_label=model_label,
        output_path=plots_dir / f"{prefix}_confusion_matrix.png",
    )

    summary = {
        "model": model_label,
        "test_samples": int(len(y_true)),
        "num_classes": int(len(class_names)),
        "accuracy": round(acc, 4),
        "weighted_precision": round(float(prec_w), 4),
        "weighted_recall": round(float(rec_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "macro_precision": round(float(prec_m), 4),
        "macro_recall": round(float(rec_m), 4),
        "macro_f1": round(float(f1_m), 4),
    }
    (eval_dir / f"{prefix}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def plot_model_comparison(comparison_records: list[dict], output_path: Path) -> None:
    if len(comparison_records) < 2:
        return

    metrics = ["accuracy", "weighted_precision", "weighted_recall", "weighted_f1", "macro_f1"]
    metric_labels = ["Accuracy", "Precision (W)", "Recall (W)", "F1-Score (W)", "Macro F1"]

    x = np.arange(len(metrics))
    width = 0.35
    colors = ["#455a64", "#2e7d32"]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for idx, rec in enumerate(comparison_records[:2]):
        vals = [rec[m] for m in metrics]
        bars = ax.bar(x + (idx - 0.5) * width, vals, width, label=rec["model"], color=colors[idx])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("Held-Out Test Set Comparison: Custom CNN vs. EfficientNetB0", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    test_csv = SPLITS_DIR / "test_split.csv"
    if not test_csv.exists():
        raise FileNotFoundError(
            f"Held-out test split not found at '{test_csv}'. Run `python -m src.train` first."
        )
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file not found at '{CLASS_NAMES_PATH}'.")

    test_df = pd.read_csv(test_csv)
    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    y_true = test_df["label_idx"].to_numpy()
    test_ds = build_tf_dataset(
        test_df, img_size=IMG_SIZE, batch_size=DEFAULT_BATCH_SIZE, shuffle=False, augment=False
    )

    comparison_records: list[dict] = []
    candidates = [
        ("Custom CNN", "custom_cnn", CNN_MODEL_PATH, EVALUATION_DIR / "custom_cnn_history.json"),
        ("EfficientNetB0", "efficientnet", EFFICIENTNET_MODEL_PATH, EVALUATION_DIR / "efficientnet_history.json"),
    ]

    for label, prefix, model_path, hist_path in candidates:
        plot_training_curves(hist_path, model_label=label, prefix=prefix)
        if not model_path.exists():
            print(f"[SKIP] {label} checkpoint not found at {model_path}.")
            continue
        print(f"\n[EVAL] Evaluating {label} on {len(y_true)} held-out test images...")
        model = tf.keras.models.load_model(model_path, compile=False)
        summary = evaluate_single_model(
            model=model, test_ds=test_ds, y_true=y_true,
            class_names=class_names, model_label=label, prefix=prefix,
        )
        comparison_records.append(summary)
        print(json.dumps(summary, indent=2))

    if comparison_records:
        comp_path = EVALUATION_DIR / "model_comparison.json"
        comp_path.write_text(json.dumps(comparison_records, indent=2), encoding="utf-8")
        plot_model_comparison(comparison_records, PLOTS_DIR / "cnn_vs_efficientnet_comparison.png")
        print(f"\n[DONE] Evaluation artifacts saved to {EVALUATION_DIR} and {PLOTS_DIR}.")
    else:
        print("[WARN] No trained models were found to evaluate.")


if __name__ == "__main__":
    main()
