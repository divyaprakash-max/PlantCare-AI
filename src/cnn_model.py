"""Custom Convolutional Neural Network (CNN) baseline for PlantCare AI."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from config.config import CNN_LEARNING_RATE, INPUT_SHAPE


def build_custom_cnn(
    num_classes: int,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    learning_rate: float = CNN_LEARNING_RATE,
) -> tf.keras.Model:
    """Build and compile the 4-block Custom CNN baseline model."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, received {num_classes}.")

    inputs = layers.Input(shape=input_shape, name="leaf_image_input")
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(inputs)

    # Block 1: Edges and leaf color boundaries
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv_block1")(x)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.ReLU(name="relu_block1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_block1")(x)

    # Block 2: Leaf vein textures and fine speckling
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv_block2")(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.ReLU(name="relu_block2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_block2")(x)

    # Block 3: Blotches, rust pustules, and concentric target rings
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv_block3")(x)
    x = layers.BatchNormalization(name="bn_block3")(x)
    x = layers.ReLU(name="relu_block3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_block3")(x)

    # Block 4: High-level semantic disease features (Grad-CAM target)
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="cnn_last_conv")(x)
    x = layers.BatchNormalization(name="bn_block4")(x)
    x = layers.ReLU(name="relu_block4")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_block4")(x)

    # Regularized spatial aggregation & softmax classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.40, name="head_dropout_1")(x)
    x = layers.Dense(256, use_bias=False, name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.ReLU(name="head_relu")(x)
    x = layers.Dropout(0.30, name="head_dropout_2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="disease_predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="PlantCare_CustomCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
