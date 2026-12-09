"""EfficientNetB0 Transfer Learning and Fine-Tuning model for PlantCare AI."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from config.config import (
    EFFICIENTNET_FINETUNE_LR,
    EFFICIENTNET_HEAD_LR,
    EFFICIENTNET_UNFREEZE_LAYERS,
    INPUT_SHAPE,
)


def build_efficientnet_model(
    num_classes: int,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    weights: str | None = "imagenet",
    learning_rate: float = EFFICIENTNET_HEAD_LR,
    dropout_rate: float = 0.35,
) -> tf.keras.Model:
    """Build Stage-1 EfficientNetB0 transfer learning model with frozen backbone."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, received {num_classes}.")

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )

    for layer in base_model.layers:
        layer.trainable = False

    # Wire head directly onto base_model.output so `top_conv` is directly accessible for Grad-CAM
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="plantcare_gap")(x)
    x = layers.BatchNormalization(name="plantcare_head_bn")(x)
    x = layers.Dropout(dropout_rate, name="plantcare_head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="plantcare_head_dense")(x)
    x = layers.Dropout(0.25, name="plantcare_head_dropout_2")(x)
    outputs = layers.Dense(
        num_classes, activation="softmax", name="plantcare_predictions"
    )(x)

    model = models.Model(
        inputs=base_model.input,
        outputs=outputs,
        name="PlantCare_EfficientNetB0",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    num_layers_to_unfreeze: int = EFFICIENTNET_UNFREEZE_LAYERS,
    learning_rate: float = EFFICIENTNET_FINETUNE_LR,
) -> tf.keras.Model:
    """Unfreeze the top N backbone layers for Stage-2 fine-tuning (keeping BatchNorm frozen)."""
    gap_idx = None
    for idx, layer in enumerate(model.layers):
        if layer.name == "plantcare_gap":
            gap_idx = idx
            break

    if gap_idx is None:
        raise ValueError("Could not locate 'plantcare_gap' head boundary layer in model.")

    backbone_layers = model.layers[:gap_idx]
    head_layers = model.layers[gap_idx:]

    freeze_until = max(0, len(backbone_layers) - num_layers_to_unfreeze)
    for layer in backbone_layers[:freeze_until]:
        layer.trainable = False

    for layer in backbone_layers[freeze_until:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    for layer in head_layers:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
