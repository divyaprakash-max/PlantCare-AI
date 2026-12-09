# Use Cases — PlantCare AI

## Summary Table

| ID | Use Case | Primary Actor | Preconditions | Main Flow | Expected Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| UC-01 | Upload plant leaf image | User | App running; valid JPG/JPEG/PNG file | Open *Disease Detection*; upload image | File passes format, size, integrity & dimension checks; preview shown |
| UC-02 | Detect plant disease | User | Valid diseased leaf uploaded; model loaded | Click *Run Disease Detection* | Displays predicted crop, disease, `Diseased` badge, confidence %, Top-3 |
| UC-03 | Identify healthy leaves | User | Valid healthy leaf uploaded; model loaded | Click *Run Disease Detection* | Displays predicted crop, `Healthy` badge, confidence %, preventative tips |
| UC-04 | View prediction confidence | User | Inference finished | Inspect confidence metric & diagnostic caption | Displays top-1 %, normalized entropy, top-2 margin, and warnings if uncertain |
| UC-05 | View top three predictions | User | Inference finished | Read *Top-3 Predictions* table | Lists top 3 classes ranked descending by probability |
| UC-06 | View Grad-CAM visualization | User | Grad-CAM toggle checked | Inspect Grad-CAM section | Displays original leaf alongside JET heatmap overlay highlighting key regions |
| UC-07 | View disease symptoms | User | Inference finished or library browsed | Read *General Symptoms* & pathogen | Displays accurate causal agent and bulleted visual symptoms |
| UC-08 | View general disease management suggestions | User | Inference finished or library browsed | Read *General Management* & references | Displays non-prescriptive practices, university extension references & disclaimer |
| UC-09 | View model performance | Reviewer / User | `python -m src.evaluate` completed | Open *Model Performance* tab | Displays actual CNN vs. EfficientNetB0 test metrics, curves & confusion matrices |
| UC-10 | Understand system limitations | Reviewer / User | App open | Open *About Project* tab or read banners | Clearly communicates lab-to-field gap, 38-class limit, OOD estimate & non-diagnostic scope |

## Detailed Flow Example (UC-02: Detect Plant Disease)
- **Actor:** Agricultural student, grower, or technical reviewer.
- **Preconditions:** `models/efficientnetb0_best.keras` and `models/class_names.json` exist locally; Streamlit app is running.
- **Trigger:** User uploads a leaf photo and clicks *Run Disease Detection*.
- **Alternate / Error Flows:**
  - *Unsupported extension (e.g., `.pdf`, `.txt`):* Validation halts immediately with an explicit error banner.
  - *Corrupted or tiny image (`<64x64px`):* Rejected cleanly without crashing the app.
  - *Missing model file:* App displays exact CLI setup commands instead of a traceback.
  - *Low confidence (`<65%`) or possible OOD upload:* App displays explicit caution warnings alongside predictions.
