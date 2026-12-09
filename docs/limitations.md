# System Limitations, Risks & Responsible AI Boundaries

## 1. Lab-to-Field Domain Shift
PlantVillage images were collected by detaching individual leaves and photographing them against uniform gray or black backgrounds under controlled illumination. Real-world field images contain soil clutter, harsh sunlight/shadows, overlapping leaves, water droplets, and variable camera angles. Performance on real field photos can be significantly lower than on held-out PlantVillage test images.

## 2. Closed-World 38-Class Assumption
A standard softmax classifier distributes 100% of its probability across the 38 known classes. If a user uploads a leaf from an unsupported crop (e.g., Rice, Wheat, Banana) or a non-plant object, the model cannot natively know the true class. PlantCare AI mitigates this using three heuristic warnings:
- Top-1 confidence threshold (`< 65%`)
- Top-1 vs. Top-2 margin ambiguity (`< 15%`)
- Out-of-Distribution (OOD) heuristic combining normalized Shannon entropy (`> 0.45`) and HSV foliage-hue ratio (`< 5%`)

**Important Caveat:** These OOD and uncertainty checks are *heuristic estimates*, not mathematical guarantees.

## 3. Single-Label Simplification
PlantCare AI predicts one primary class per leaf. In actual farms, a single leaf may suffer simultaneously from multiple pathogens, insect damage, herbicide drift, or abiotic nutrient deficiency (e.g., nitrogen/magnesium chlorosis) that visually mimics viral or fungal symptoms.

## 4. Grad-CAM Spatial Resolution Limit
EfficientNetB0's final convolutional layer (`top_conv`) operates at a `7 x 7` spatial grid before upsampling to original resolution. Consequently, Grad-CAM highlights broad lesion regions rather than pixel-exact fungal spore boundaries.

## 5. Non-Diagnostic Educational Scope
PlantCare AI is an academic B.Tech AI/ML prototype intended for preliminary visual screening and educational demonstration. It does **not** replace plant pathologists, laboratory PCR/culture assays, or licensed agricultural extension advisors, and does not prescribe chemical fungicide/pesticide dosages.
