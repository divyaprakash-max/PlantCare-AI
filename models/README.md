# Trained Model Artifacts (models/)

Trained .keras weight files are excluded from Git via .gitignore because they exceed standard GitHub file-size best practices.

## Files Created Locally After Training
Running python -m src.train --model both creates:
- models/custom_cnn_best.keras — Best validation-loss Custom CNN checkpoint
- models/efficientnetb0_best.keras — Best validation-loss EfficientNetB0 checkpoint
- models/class_names.json — Ordered list of class labels matching output neuron indices
- models/model_metadata.json — Seed, hyperparameters, mode, and training duration metadata

## Download Pretrained Model Weights
To run the Streamlit application immediately without retraining, download the trained model files from Google Drive and place them directly inside this models/ folder:

- Google Drive Link: [Download Trained Models (Google Drive)](https://drive.google.com/drive/folders/194qWbZcV2WVUyW_DotS7mFpC4pGZLB7I?usp=drive_link)

Files included in the Drive folder:
1. efficientnetb0_best.keras
2. custom_cnn_best.keras
3. class_names.json

Once placed in models/, launch the app from the project root with:
`powershell
streamlit run app.py