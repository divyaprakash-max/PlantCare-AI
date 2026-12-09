# Evaluation Results & Plots (`results/`)

This folder stores genuine experimental outputs generated exclusively by `python -m src.train` and `python -m src.evaluate`. No fake or placeholder metrics are committed.

## Subdirectories
- `results/evaluation/`:
  - `dataset_audit_report.json` (actual image counts, corrupted & duplicate removals)
  - `custom_cnn_history.json` & `efficientnet_history.json`
  - `custom_cnn_metrics.json`, `efficientnet_metrics.json`, `model_comparison.json`
  - `*_classification_report.txt` & `.csv`
  - `*_confusion_matrix.npy`
- `results/plots/`:
  - `custom_cnn_accuracy_curve.png`, `custom_cnn_loss_curve.png`, `custom_cnn_confusion_matrix.png`
  - `efficientnet_accuracy_curve.png`, `efficientnet_loss_curve.png`, `efficientnet_confusion_matrix.png`
  - `cnn_vs_efficientnet_comparison.png`
