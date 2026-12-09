# Technical Viva Preparation — 42 Project-Specific Questions & Answers

## Section 1: Python, Modular Architecture & Engineering
1. **Why is PlantCare AI split into `config/`, `src/`, `tests/`, and `app.py` instead of a single script?**  
   Separation of concerns makes each stage independently testable, reusable across notebooks/CLI/Streamlit, and prevents train/serve skew because training and inference share `config/config.py` and `src/preprocessing.py`.
2. **What is train/serve skew and how did you prevent it?**  
   Train/serve skew happens when training images are preprocessed differently from deployment images. Both `tf.data` and `preprocess_pil_image()` output bilinearly resized `224x224` float32 RGB tensors in `[0, 255]`, and pixel scaling is embedded directly inside each saved model graph.
3. **Why use `tf.data.Dataset` with `AUTOTUNE` instead of loading all images into RAM as a NumPy array?**  
   54,000+ float32 `224x224x3` images would consume ~32 GB of RAM. `tf.data` streams, decodes, batches, and prefetches images asynchronously with low memory usage.
4. **Why set global random seeds (`42`) across Python, NumPy, and TensorFlow?**  
   Fixed seeds ensure reproducible stratified splits, balanced subset sampling, and fair experimental comparisons between Custom CNN and EfficientNetB0.
5. **Why are raw dataset images and `.keras` model weights listed in `.gitignore`?**  
   Git is optimized for source code, not multi-gigabyte datasets or large binary weights. Excluding them keeps the repository clean and fast while documenting separate download instructions.

## Section 2: CNNs, Convolution, Pooling & Activations
6. **Why use a CNN instead of a standard Multi-Layer Perceptron (Dense network) for leaf images?**  
   Flattening a `224x224x3` image produces 150,528 features and destroys 2D spatial layout. CNNs use shared local `3x3` kernels that capture spatial hierarchy and translation invariance with far fewer parameters.
7. **What does a `3x3` Conv2D filter learn across deeper blocks?**  
   Early blocks learn edges and color boundaries; intermediate blocks capture leaf veins and fine speckles; deeper blocks capture necrotic rings, blotches, mildew patches, and rust pustules.
8. **Why use `padding="same"` in Conv2D layers?**  
   It preserves spatial resolution across convolutions so disease symptoms near leaf edges (such as Late Blight margins) are not lost prematurely.
9. **What does `MaxPooling2D(2, 2)` accomplish?**  
   It halves feature map width and height by taking the maximum activation per `2x2` patch, reducing compute, expanding receptive fields, and providing slight spatial invariance.
10. **Why did you use `GlobalAveragePooling2D` instead of `Flatten` before Dense layers?**  
    `Flatten` on a `14x14x256` feature map yields 50,176 values, exploding Dense parameter count and causing severe overfitting. `GlobalAveragePooling2D` reduces each channel to its spatial mean (256 values), acting as strong structural regularization.
11. **Why use ReLU (`max(0, x)`) instead of Sigmoid in hidden layers?**  
    Sigmoid saturates for large inputs and causes vanishing gradients in deep networks. ReLU keeps gradients constant (`1`) for positive activations, accelerates convergence, and induces sparsity.
12. **What does the Softmax output layer compute?**  
    Softmax exponentiates the `K` class logits and divides by their sum, producing a valid probability distribution in `[0, 1]` summing to `1.0`.
13. **Why set `use_bias=False` on Conv2D layers placed right before BatchNormalization?**  
    BatchNormalization subtracts the mini-batch mean and adds its own learnable shift parameter `beta`, making any preceding Conv2D bias redundant.

## Section 3: Regularization, Optimization & Loss
14. **How does Batch Normalization stabilize training?**  
    It normalizes channel activations to zero mean and unit variance per mini-batch during training (and uses moving statistics during inference), reducing internal covariate shift and allowing faster learning rates.
15. **Why must BatchNormalization layers inside EfficientNetB0 stay frozen during Stage-2 fine-tuning?**  
    Updating ImageNet running mean/variance statistics on small fine-tuning batches can destabilize pretrained features and cause sudden validation drops.
16. **What is overfitting and how do you spot it on training/validation curves?**  
    Overfitting occurs when a model memorizes training samples instead of generalizing. It appears when training loss keeps decreasing and training accuracy nears 100%, while validation loss stalls and rises.
17. **What five mechanisms in PlantCare AI reduce overfitting?**  
    Training-only data augmentation, `GlobalAveragePooling2D`, `Dropout`, `EarlyStopping(restore_best_weights=True)`, and transfer learning with frozen early layers.
18. **How does Dropout behave differently at training time vs. inference time?**  
    During training, Dropout randomly zeros a fraction `p` of activations and scales survivors by `1/(1-p)`. During inference, Dropout is turned off so all neurons contribute deterministically.
19. **Why use `SparseCategoricalCrossentropy` instead of `CategoricalCrossentropy`?**  
    They compute the identical negative log-likelihood loss `-log(p_true)`, but the sparse version accepts integer class IDs (`0..37`) directly without allocating one-hot matrices.
20. **Why choose the Adam optimizer?**  
    Adam combines momentum (first moment) with adaptive per-parameter learning rates (second moment), giving fast, stable convergence for both from-scratch CNNs and fine-tuned backbones.
21. **What are the roles of `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`?**  
    `ModelCheckpoint` saves only the best validation-loss weights; `EarlyStopping` halts redundant epochs and restores best weights; `ReduceLROnPlateau` lowers the learning rate when progress plateaus.
22. **Why pass balanced `class_weight` into `model.fit()`?**  
    PlantVillage has uneven class sizes; inverse-frequency weights penalize errors on underrepresented diseases more heavily so minority classes are not neglected.

## Section 4: Transfer Learning, ImageNet & EfficientNetB0
23. **What is Transfer Learning and why does it work for plant leaves?**  
    Transfer Learning reuses visual representations learned on a massive source dataset (ImageNet, 1.2M images). Early filters (edges, color gradients, textures) transfer directly to leaf pathology, speeding convergence and improving generalization.
24. **Why choose EfficientNetB0 over VGG16 or ResNet50?**  
    EfficientNetB0 applies compound scaling across depth, width, and resolution using mobile inverted bottleneck (`MBConv`) blocks with Squeeze-and-Excitation. It has ~4–5M parameters vs. VGG16's ~138M, delivering strong accuracy with fast laptop inference.
25. **What does `include_top=False` do when loading EfficientNetB0?**  
    It strips ImageNet's 1,000-class classification head so we can attach a custom head matching our plant disease classes.
26. **Why train EfficientNetB0 in two stages instead of unfreezing all layers at Epoch 1?**  
    Randomly initialized head weights produce large initial gradients that would corrupt pretrained ImageNet filters if backpropagated immediately. Stage 1 aligns the head first; Stage 2 unfreezes top layers with a 100x lower learning rate (`1e-5`) for safe adaptation.
27. **Why did you also build a Custom CNN baseline instead of using only EfficientNetB0?**  
    A baseline built from scratch quantifies the actual benefit of transfer learning on the identical test split rather than assuming pretrained models always win.

## Section 5: Data Splitting, Augmentation & Metrics
28. **Why split into three sets (70% train / 15% val / 15% test) instead of just train/test?**  
    Validation guides early stopping, checkpoint selection, and learning-rate decay. Because the model indirectly adapts to validation, an untouched 15% test set is required for an unbiased final score.
29. **Why use *stratified* splitting?**  
    Stratification preserves identical class proportions across train, validation, and test splits, ensuring even small disease classes appear reliably in every split.
30. **Why run SHA-256 deduplication *before* splitting?**  
    If exact duplicate images remain in the raw folder, one copy can land in training and another in testing, causing data leakage and artificially inflated accuracy.
31. **Why apply data augmentation only to the training split?**  
    Augmentation teaches invariance to leaf orientation, scale, and lighting. Validation and test splits must remain unmodified so metrics reflect real evaluation inputs consistently.
32. **Define Precision, Recall, and F1-score for plant disease classification.**  
    Precision = `TP / (TP + FP)` (reliability of a positive disease alert). Recall = `TP / (TP + FN)` (proportion of truly diseased leaves caught). F1 = `2 * Precision * Recall / (Precision + Recall)`.
33. **Why is Accuracy alone insufficient for multi-class plant disease detection?**  
    High overall accuracy can hide poor recall on smaller disease classes and conceals high-cost False Negatives (missing contagious diseases like Potato Late Blight).
34. **What is the difference between Macro F1 and Weighted F1?**  
    Macro F1 weights every class equally regardless of sample count (exposing weak minority classes); Weighted F1 weights classes by their test support.
35. **What does a Confusion Matrix reveal that scalar metrics do not?**  
    It pinpoints exact confused class pairs—such as visually similar tomato leaf spots—guiding targeted data collection and error analysis.

## Section 6: Explainable AI (Grad-CAM)
36. **How does Grad-CAM generate a heatmap?**  
    Using `tf.GradientTape`, it computes gradients of the target class score with respect to the last convolutional feature maps, global-average-pools them into channel weights, computes the weighted sum of feature maps, applies ReLU, normalizes to `[0, 1]`, and overlays it on the original leaf.
37. **Why target the *last* convolutional layer (`top_conv` / `cnn_last_conv`) for Grad-CAM?**  
    It preserves coarse 2D spatial geometry (`7x7` in EfficientNetB0) while encoding the highest-level semantic disease features; Dense layers discard spatial coordinates.
38. **Why apply ReLU inside Grad-CAM?**  
    ReLU retains only spatial activations that positively increase the predicted class score, filtering out features supporting competing classes.
39. **Why did you wire EfficientNetB0's head directly to `base_model.output` instead of nesting it as a submodel?**  
    Flat Functional wiring exposes `top_conv` directly in `model.layers`, ensuring `tf.GradientTape` computes gradients cleanly in both Keras 2 and Keras 3.

## Section 7: Streamlit, Safeguards, Limitations & Deployment
40. **Why decorate model loading with `@st.cache_resource` in `app.py`?**  
    Streamlit reruns scripts top-to-bottom on user interaction; `@st.cache_resource` keeps the loaded Keras model in memory across clicks instead of reloading weights every time.
41. **Why can a softmax model still show high confidence on an unsupported crop or non-leaf image?**  
    Softmax forces probabilities across the 38 known classes to sum to 1 (closed-world assumption). PlantCare AI pairs low-confidence thresholds, top-2 margin checks, normalized Shannon entropy, and a foliage-color heuristic to warn users—explicitly noting these are estimates, not guarantees.
42. **What is the main limitation of PlantVillage and how would you make PlantCare AI field-ready?**  
    PlantVillage suffers from a lab-to-field domain gap (clean backgrounds, single detached leaves). Field readiness requires fine-tuning on in-field datasets (e.g., PlantDoc), adding an explicit background/OOD detector, supporting multi-label co-infections, calibrating probabilities, and exporting to TensorFlow Lite for offline mobile use.
